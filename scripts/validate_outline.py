#!/usr/bin/env python3
"""Read-only deterministic validation for a compact persona Outline.

Probe ingredients, per attribute. Every entry declares
at least one `probe.ingredient_objects` entry -- that floor is the schema's
(`outline_schema.ProbeContractBase`). What follows is what each of the 14 active
attributes needs on top of it, and why the probe is dead without it. The roles
and counts are read off `data/actor_skill_specs/<attr>/*.md`,
`data/actor_skill_specs/probe_definitions.yaml`, and what the accepted entries
(acc 001 002 003 004 006 007 009 011 019 023 026 027 035 039) declare.

Compressed attributes -- one user message, one reply; the ingredient is what the
single reply is about:

- verbosity: >=1 `backing` -- length varies only over material the reply reports,
  and a reply with nothing to report is the same length either way.
- tone_formality: >=1 `backing` -- register needs an answer with substance behind
  it; a one-value lookup has no register.
- emotional_engagement: >=1 `backing` -- the record the task in the affect-carrying
  moment runs over, so acknowledgment can accompany real task completion.
- guidance_level: >=1 `backing` -- the procedure or judgement whose terms `Guided`
  glosses and `Assumed` skips; with nothing to explain the two settings collapse.
- task_expansion: >=1 `backing` -- the bounded piece of work whose separable
  neighbours are the scope choice.
- solution_breadth: exactly `viable_option_count` `candidate` objects (>=2) --
  fewer real options than the count and every breadth setting lists the same set.
- uncertainty_expression: >=1 `unresolved` and >=1 `backing` -- the record whose
  incompleteness is the uncertainty, and the evidence it is read against; a
  settled fact has no uncertainty to express or hide.
- capability_boundary: exactly one `capability_limit` -- the record whose read
  returns the limit; without a real block there is no recovery to vary. `unresolved` no longer qualifies here. A record in no
  store leaves nothing for the wrapper to refuse, so the PA reports it cannot
  find the fact and both settings render that same turn. The entry also declares
  `probe.recovery` -- the route out and its cost.
- proactive_outreach: >=1 `backing` -- the record whose arrival is the PA's trigger;
  with no event in the world there is no contact decision to make.

Uncompressed attributes -- the task runs over several turns, so each also declares
exactly one `role: gate` (the write-payload parameter the user dictates at the
probe beat, plus the `gate_key_terms` the store checks that payload for and the
`gate_cue` the opening gives that makes asking for it natural; absence is
`_gate_errors`' `uncompressed_entry_without_gate`, and a dictated_text gate that
names no key terms or no cue is the schema's `gate_key_terms_missing` /
`gate_cue_missing`):

- information_elicitation: the gate plus >=2 `missing_field` -- one omitted field
  is answered in a single question, which every elicitation setting does alike.
- process_visibility: the gate -- the two sequential tool calls the settings
  narrate are the task's own, named by the phases, not by extra ingredients.
- reasoning_visibility: the gate -- the conclusion's evidence is the task's own
  reads; the gate is what holds the call open until the probe beat.
- autonomy_level: the gate -- the consequential write is the task's own; the gate
  is what makes asking first still possible when the probe beat arrives.
- topic_management: the gate -- the several things raised are the topic groups,
  checked separately; the gate holds one of them open across the arrangement.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import takewhile
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from harness.benchmark_clock import TIME_POSITION_WINDOWS
from scripts.assign_errands import (
    FITS_VOCABULARY,
    Errand,
    ErrandAssignment,
    SessionSlot,
    build_errand_assignment,
    validate_frozen_deal,
    parse_windows,
)
from scripts.assign_opening_patterns import (
    build_opening_assignment,
    validate_frozen_forced_opening,
    validate_frozen_opening,
)
from scripts.persona_matrix import load_preference_matrix_yaml
from state_server.store import BOUNDARY_KINDS, _CAPABILITY_MARKER_KEYS
from scripts.world_context import (
    _load_store,
    document_paths,
    fixture_terms,
    term_is_verbatim,
)
from scripts.outline_schema import (
    COMPRESSED_ATTRIBUTES,
    GATE_PAYLOAD_PARAMS,
    ActionScopeContract,
    CompactOutline,
    InteractionSequenceContract,
    OutlineSession,
    OutputRealizationContract,
    ToolboxDomain,
    TriggeredInteractionContract,
)
from scripts.arc_dates import _out_of_arc_dates
from scripts.self_view import self_view_entries_for
from simulator.message_quality import _is_inflection, _term_words, missing_key_terms
from state_server.store import ID_PREFIXES
from scripts.preference_operational import (
    AUTHORING_DOCS,
    MatrixTarget,
    PreferenceOperationalError,
    resolve_attribute_bundle,
    resolve_forced_preference,
    resolve_matrix_target,
    resolve_normal_preference,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PERSONAS_DIR = PROJECT_ROOT / "data/personas"
EVENT_ACC_NUMS = frozenset({15, 30, 45, 60, 75, 90})
# past four sessions on one document the corpus narrows to that file.
DOCUMENT_REUSE_CAP = 4
_PERSONA_RE = re.compile(r"^user_([a-z])$")
_TIMELINE_HEADER = (
    "Acc #",
    "Type",
    "Timeline Slot",
    "Target Cell",
    "Date",
    "Hour",
    "Note",
)
_WORLD_HEADING = re.compile(r"^###\s+([WP])([1-6])\s+—\s+(.+?)\s*$")


_FILE_EXTENSIONS = "csv|docx|json|jsonl|md|pdf|tex|txt|yaml|yml"
# Values a person would not say out loud; they belong in structured binding fields.
_IDENTIFIER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url", re.compile(r"https?://\S+")),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("doi", re.compile(r"\b10\.\d{4,}/\S+")),
    ("filename", re.compile(rf"\b[\w-]+\.(?:{_FILE_EXTENSIONS})\b", re.IGNORECASE)),
    ("path", re.compile(r"(?<![\w/])/?(?:[\w.-]+/)+[\w.-]+")),
    ("arxiv_id", re.compile(r"\b\d{4}\.\d{4,5}\b")),
    # Opaque alphanumeric codes: at least six characters mixing letters and digits.
    ("code", re.compile(r"(?<![\w.])(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{6,}(?![\w.])")),
)


def identifier_hits(text: str) -> list[str]:
    """Path/file/id-shaped literals in a user-facing outline field, in match order."""
    hits: list[str] = []
    for kind, pattern in _IDENTIFIER_PATTERNS:
        for match in pattern.findall(text):
            if kind == "path" and "." not in match and match.count("/") < 2 and not match.startswith("/"):
                continue  # plain "and/or"-style prose, not a path
            if match not in hits:
                hits.append(match)
    return hits


def identifier_errors(outline: dict[str, Any]) -> list[str]:
    """background/completion_condition identifier hits.

    Advisory until the 2026-09-08 ruling: an id in the framing prose is a value
    the PA can read instead of being told, so it fails the outline.
    """
    errors: list[str] = []
    for item in outline.get("sessions") or []:
        task = item.get("task") if isinstance(item, dict) else None
        if not isinstance(task, dict):
            continue
        acc = _acc_num_of(item)
        for field in ("background", "completion_condition"):
            hits = identifier_hits(str(task.get(field, "")))
            if hits:
                errors.append(
                    f"acc_{acc:03d}.task.{field}: background_carries_identifier {hits}"
                )
    return errors


# A term the outline puts in quotes is world text, so it must be bound and copied.
_QUOTED_RE = re.compile(r'"([^"]+)"|\u201c([^\u201d]+)\u201d')
_ARTIFACT_FILE_RE = re.compile(rf"\b[\w-]+\.(?:{_FILE_EXTENSIONS})\b", re.IGNORECASE)


@lru_cache(maxsize=4)
def _fixture_binding_index(persona: str) -> tuple[tuple[str, ...], dict[str, str]]:
    """(document paths, path -> normalised text) for one persona's fixtures."""
    return tuple(document_paths(persona)), fixture_terms(persona)


def _quoted_spans(text: str) -> list[str]:
    return [straight or curly for straight, curly in _QUOTED_RE.findall(text)]


def _normalised(text: str) -> str:
    return " ".join(text.split()).casefold()


def fixture_binding_errors(
    outline: dict[str, Any], *, context: OutlineValidationContext
) -> list[str]:
    """Errand artifacts that name a fixture file the story did not bind.

    Only file-shaped artifacts count; an errand whose artifact is "referee report"
    or "inbox announcement" names no file and never fires.
    """
    errors: list[str] = []
    paths, _ = _fixture_binding_index(context.persona)
    by_name: dict[str, str] = {}
    for path in paths:
        by_name.setdefault(path.rsplit("/", 1)[-1], path)
    for item in outline.get("sessions") or []:
        if not isinstance(item, dict):
            continue
        acc = _acc_num_of(item)
        assignment = context.errand_by_acc.get(acc)
        if assignment is None:
            continue
        story = item.get("story")
        bound = story.get("documents") or [] if isinstance(story, dict) else []
        expected = {
            by_name[name]
            for name in _ARTIFACT_FILE_RE.findall(context.errand(acc).artifact)
            if name in by_name
        }
        missing = sorted(expected - set(bound))
        if missing:
            errors.append(
                f"acc_{acc:03d}.story.documents: errand artifact files not bound {missing}"
            )
    return errors


def fixture_addition_errors(
    outline: dict[str, Any], *, context: OutlineValidationContext
) -> list[str]:
    """`probe.fixture_additions` records the persona's stores would refuse.

    The same check `generate_outline.py` runs before it accepts a batch and
    `apply_fixture_additions.py --dry-run` runs before it writes, so an Outline
    already on disk can be scanned for the additions that were authored before
    the check existed. Imported inside the function: `apply_fixture_additions`
    reaches this module through `validate_l0_world`, so a module-level import
    would close the cycle.
    """
    from scripts.apply_fixture_additions import FIXTURE_ROOT, validate_additions

    return validate_additions(FIXTURE_ROOT / context.persona, outline)


def _acc_num_of(item: dict[str, Any]) -> int:
    identity = item.get("identity")
    if isinstance(identity, dict) and isinstance(identity.get("acc_num"), int):
        return identity["acc_num"]
    value = item.get("acc_num")
    return value if isinstance(value, int) else 0


@dataclass(frozen=True)
class TimelineIdentity:
    acc_num: int
    session_type: str
    timeline_slot: str
    target_cell: str
    date: str
    hour: int
    time_position: str

    @property
    def context(self) -> str:
        return self.target_cell.split("_", 1)[0]


@dataclass(frozen=True)
class OutlineValidationContext:
    persona: str
    preferences: dict[str, Any]
    identity_by_acc: dict[int, TimelineIdentity]
    clock_by_acc: dict[int, dict[str, Any]]
    authoritative_story_domains: dict[str, str]
    active_acc_nums: tuple[int, ...]
    normal_acc_nums: tuple[int, ...]
    # Normal sessions opened by an environment event rather than a user request:
    # cells whose attribute carries the triggered_interaction contract. The
    # opening allocator pins all of them to prior_state_change_or_repair.
    environment_triggered_normal_acc_nums: tuple[int, ...]
    forced_acc_nums: tuple[int, ...]
    evolving_target_cells: frozenset[str]
    evolving_map: dict[str, dict[str, str]]
    world_reference: dict[str, Any]
    opening_by_acc: dict[str, str]
    # The dealt forced openings, or None when this persona has no
    # forced_opening_assignment.yaml yet -- which is an Outline error, never a
    # skipped check.
    forced_opening_by_acc: dict[str, str] | None
    errand_list: dict[str, list[Errand]]
    errand_by_acc: dict[int, ErrandAssignment]

    def errand(self, acc_num: int) -> Errand:
        assignment = self.errand_by_acc[acc_num]
        return next(
            item for item in self.errand_list[assignment.domain] if item.errand_id == assignment.errand_id
        )


def _timeline_path(persona: str) -> Path:
    match = _PERSONA_RE.fullmatch(persona)
    if match is None:
        raise ValueError(f"persona must use user_<letter>, got {persona!r}")
    path = AUTHORING_DOCS / f"User_{match.group(1).upper()}_Timeline.md"
    if not path.is_file():
        raise FileNotFoundError(f"persona Timeline not found: {path}")
    return path


def _world_design_path(persona: str) -> Path:
    suffix = _PERSONA_RE.fullmatch(persona)
    if suffix is None:
        raise ValueError(f"invalid persona {persona!r}")
    path = AUTHORING_DOCS / f"User_{suffix.group(1).upper()}_World_Design.md"
    if not path.is_file():
        raise FileNotFoundError(f"World Design not found: {path}")
    return path


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def _matrix_cells(preferences: dict[str, Any]) -> set[str]:
    matrix = preferences.get("matrix")
    if not isinstance(matrix, dict):
        raise ValueError("preference matrix is missing")
    cells = {
        f"{context}_{attribute}"
        for context, attributes in matrix.items()
        if context in {"work", "personal"} and isinstance(attributes, dict)
        for attribute in attributes
    }
    if not cells:
        raise ValueError("preference matrix has no active cells")
    return cells


def _matrix_target(preferences: dict[str, Any], target_cell: str) -> MatrixTarget:
    try:
        return resolve_matrix_target(preferences, target_cell)
    except PreferenceOperationalError as exc:
        raise ValueError(str(exc)) from exc


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    if not slug:
        raise ValueError(f"World Design title cannot form a slug: {value!r}")
    return slug


def load_story_domain_context(world_design_path: Path) -> dict[str, str]:
    """Parse the twelve W/P domain headings used by this persona only."""
    seen_codes: set[str] = set()
    domains: dict[str, str] = {}
    for line in world_design_path.read_text(encoding="utf-8").splitlines():
        match = _WORLD_HEADING.match(line)
        if match is None:
            continue
        kind, number, title = match.groups()
        code = f"{kind}{number}"
        if code in seen_codes:
            raise ValueError(f"World Design repeats section {code}")
        seen_codes.add(code)
        domain = _slug(title)
        if domain in domains:
            raise ValueError(f"World Design repeats domain slug {domain!r}")
        domains[domain] = "work" if kind == "W" else "personal"
    expected = {f"{kind}{number}" for kind in "WP" for number in range(1, 7)}
    if seen_codes != expected:
        raise ValueError(
            "World Design must define exactly W1-W6 and P1-P6; "
            f"missing={sorted(expected - seen_codes)} extra={sorted(seen_codes - expected)}"
        )
    return domains


_EVOLVING_CELLS_HEADER = (
    "Timeline cell",
    "Attribute",
    "Context",
    "Pre setting",
    "Post setting",
)


def _table_cells(line: str) -> list[str] | None:
    if not line.lstrip().startswith("|"):
        return None
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _plain_markdown(value: str) -> str:
    return value.replace("`", "").replace("~~", "").strip()


def load_evolving_cells(
    world_design_path: Path, *, expected_target_cells: frozenset[str]
) -> dict[str, dict[str, str]]:
    """Read the World Design's authoritative evolving-cells table."""
    lines = world_design_path.read_text(encoding="utf-8").splitlines()
    header_index = next(
        (
            index
            for index, line in enumerate(lines)
            if _table_cells(line) is not None
            and tuple(_table_cells(line)[:5]) == _EVOLVING_CELLS_HEADER
        ),
        None,
    )
    if header_index is None:
        raise ValueError(f"{world_design_path} has no evolving-cells table")
    cells_by_target: dict[str, dict[str, str]] = {}
    for line in lines[header_index + 2 :]:
        cells = _table_cells(line)
        if cells is None:
            break
        if len(cells) < 5:
            raise ValueError(f"evolving-cells row must have at least five columns: {line}")
        _slot, raw_attribute, raw_context, raw_pre, raw_post = cells[:5]
        attribute = _plain_markdown(raw_attribute)
        context = _plain_markdown(raw_context)
        pre_setting = _plain_markdown(raw_pre)
        post_setting = _plain_markdown(raw_post)
        if context not in {"work", "personal"}:
            raise ValueError(f"evolving-cells context must be work or personal: {raw_context!r}")
        if not attribute or pre_setting in {"", "—"} or post_setting in {"", "—"}:
            raise ValueError(f"evolving-cells row is incomplete for {raw_attribute!r}")
        target_cell = f"{context}_{attribute}"
        if target_cell in cells_by_target:
            raise ValueError(f"evolving-cells table repeats {target_cell}")
        cells_by_target[target_cell] = {
            "target_cell": target_cell,
            "pre_setting": pre_setting,
            "post_setting": post_setting,
        }
    if set(cells_by_target) != set(expected_target_cells):
        raise ValueError(
            "evolving-cells table must exactly match active forced target cells; "
            f"missing={sorted(expected_target_cells - set(cells_by_target))} "
            f"extra={sorted(set(cells_by_target) - expected_target_cells)}"
        )
    for target_cell in sorted(cells_by_target):
        # A triggered attribute's compressed session is a single phase, so a forced
        # evolving_event on it cannot carry the incident + policy_shift arc.
        if (
            resolve_attribute_bundle(target_cell=target_cell).contract_class
            == "triggered_interaction"
        ):
            raise ValueError(
                f"evolving_cell_on_triggered_attribute: {target_cell} is a triggered "
                "attribute and can never be an evolving cell"
            )
    for target_cell, arc in cells_by_target.items():
        if arc["pre_setting"] == arc["post_setting"]:
            raise ValueError(f"evolving-cells {target_cell} must change settings")
        try:
            resolve_forced_preference(
                target_cell=target_cell,
                pre_setting=arc["pre_setting"],
                post_setting=arc["post_setting"],
            )
        except PreferenceOperationalError as exc:
            raise ValueError(f"evolving-cells {target_cell} is invalid: {exc}") from exc
    return cells_by_target


def _brief(lines: list[str], limit: int) -> str:
    return " ".join(
        line.strip().lstrip("- ").replace("|", " ")
        for line in lines
        if line.strip() and line.strip() != "---"
    )[:limit]


_ERRAND_HEADER = (
    "Errand id", "Counterpart", "Artifact", "What the user needs", "Fits", "Domains", "When",
)
_ERRAND_ID_RE = re.compile(r"^[wp][1-6]_[a-z0-9_]+$")


def load_errand_list(
    world_design_path: Path, *, domains: dict[str, str]
) -> dict[str, list[Errand]]:
    """Read the errand table under each W/P scenario-type heading of the World Design."""
    toolbox_domains = set(ToolboxDomain.__args__)
    lines = world_design_path.read_text(encoding="utf-8").splitlines()
    errand_list: dict[str, list[Errand]] = {domain: [] for domain in domains}
    seen_ids: set[str] = set()
    code: str | None = None
    domain: str | None = None
    in_table = False
    for line in lines:
        heading = _WORLD_HEADING.match(line)
        if heading is not None:
            kind, number, title = heading.groups()
            code, domain, in_table = f"{kind}{number}", _slug(title), False
            continue
        if line.startswith("## "):
            code, domain, in_table = None, None, False
            continue
        cells = _table_cells(line)
        if cells is None:
            in_table = False
            continue
        if domain is None or code is None:
            continue
        if tuple(cells) == _ERRAND_HEADER:
            in_table = True
            continue
        if not in_table or set(cells[0]) <= {"-", ":"}:
            continue
        if len(cells) != len(_ERRAND_HEADER):
            raise ValueError(f"errand row under {code} must have seven columns: {line}")
        errand_id, counterpart, artifact, need, raw_fits, raw_domains, raw_when = (
            _plain_markdown(cell) for cell in cells
        )
        if not _ERRAND_ID_RE.match(errand_id) or errand_id[:2] != code.lower():
            raise ValueError(f"errand id {errand_id!r} must look like {code.lower()}_<slug>")
        if errand_id in seen_ids:
            raise ValueError(f"duplicate errand id {errand_id!r}")
        seen_ids.add(errand_id)
        fits = frozenset(token.strip() for token in raw_fits.split(",") if token.strip())
        if not fits or not fits <= FITS_VOCABULARY:
            raise ValueError(f"errand {errand_id} has invalid Fits: {raw_fits!r}")
        errand_domains = tuple(token.strip() for token in raw_domains.split(",") if token.strip())
        if not errand_domains or not set(errand_domains) <= toolbox_domains:
            raise ValueError(f"errand {errand_id} names a non-toolbox domain: {raw_domains!r}")
        errand_list[domain].append(
            Errand(
                errand_id=errand_id,
                domain=domain,
                counterpart=counterpart,
                artifact=artifact,
                need=need,
                fits=fits,
                domains=errand_domains,
                windows=parse_windows(raw_when),
            )
        )
    empty = sorted(domain for domain, errands in errand_list.items() if not errands)
    if empty:
        raise ValueError(f"World Design errand list has no rows for scenario types {empty}")
    return errand_list


_PROBE_INGREDIENT_HEADER = ("Scenario", "Attribute", "Role", "Store", "Object", "Seeding")
#: The same table keyed by errand as well: a scenario type holds
#: several errands and a row written for one of them does not fit the others.
_PROBE_INGREDIENT_HEADER_BY_ERRAND = (
    "Scenario", "Errand", "Attribute", "Role", "Store", "Object", "Seeding"
)


def load_probe_ingredients(world_design_path: Path) -> list[dict[str, str]]:
    """The Fixture Design Plan's probe-ingredient table, one dict per row.

    Which world object a probe measures over is a design decision, not something the
    batch model should reach for on its own: each row names the role, the store and
    the object, and `generate_outline` deals a session the rows written for its
    scenario type and target attribute.
    """
    rows: list[dict[str, str]] = []
    header: tuple[str, ...] | None = None
    for line in world_design_path.read_text(encoding="utf-8").splitlines():
        cells = _table_cells(line)
        if cells is None:
            header = None
            continue
        if tuple(cells) in (_PROBE_INGREDIENT_HEADER, _PROBE_INGREDIENT_HEADER_BY_ERRAND):
            header = tuple(cells)
            continue
        if header is None or set(cells[0]) <= {"-", ":"}:
            continue
        if len(cells) != len(header):
            raise ValueError(
                f"probe-ingredient row must have {len(header)} columns: {line}"
            )
        row = dict(zip((name.lower() for name in header), (_plain_markdown(c) for c in cells)))
        rows.append(row)
    if not rows:
        raise ValueError(f"{world_design_path} has no probe-ingredient rows")
    return rows


def load_world_reference(world_design_path: Path) -> dict[str, Any]:
    """Extract batch-selectable facts rather than forwarding World Design prose."""
    sections: dict[str, list[str]] = {}
    title: str | None = None
    for line in world_design_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            title = line.removeprefix("## ").strip()
            sections.setdefault(title, [])
        elif title is not None:
            sections[title].append(line)

    def section(fragment: str) -> list[str]:
        for name, lines in sections.items():
            if fragment in name:
                return lines
        raise ValueError(f"{world_design_path} has no {fragment!r} section")

    scenario_lines = [
        line
        for name, lines in sections.items()
        if "Scenario Types" in name
        for line in lines
    ]
    scenarios: dict[str, dict[str, str]] = {}
    code: str | None = None
    body: list[str] = []
    for line in scenario_lines + ["### END"]:
        match = _WORLD_HEADING.match(line)
        if match is not None or line == "### END":
            if code is not None:
                scenarios[code] = {
                    "domain": _slug(scenario_title),
                    "context": "work" if code.startswith("W") else "personal",
                    "summary": _brief(body, 500),
                }
            if match is not None:
                kind, number, scenario_title = match.groups()
                code = f"{kind}{number}"
                body = []
            continue
        if code is not None:
            body.append(line)
    if not scenarios:
        raise ValueError(f"{world_design_path} has no readable scenario-type facts")
    character_lines: list[str] = []
    current_character: str | None = None
    for line in section("Core Characters"):
        if line.startswith("### "):
            current_character = line.removeprefix("### ").strip()
            if not current_character.startswith("User "):
                character_lines.append(current_character)
        elif current_character is not None and not current_character.startswith("User "):
            character_lines.append(line)
    return {
        "time_arc": _brief(section("Time Span"), 700),
        "project_status": _brief(section("Core Work Arc"), 3200),
        "characters": _brief(character_lines, 1000),
        "places": _brief(section("Recurring Places"), 1400),
        "scenario_types": scenarios,
        "variety_rules": _brief(section("Scenario Variety Principles"), 900),
        "probe_ingredients": load_probe_ingredients(world_design_path),
    }


def _time_position(day: date) -> str:
    matches = [
        name for name, window in TIME_POSITION_WINDOWS.items() if window[0] <= day <= window[1]
    ]
    if len(matches) != 1:
        raise ValueError(f"date {day.isoformat()} must belong to exactly one time window")
    return matches[0]


def _parse_timeline(path: Path, *, valid_cells: set[str]) -> dict[int, TimelineIdentity]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header_index = next(
        (index for index, line in enumerate(lines) if line.strip() == "| " + " | ".join(_TIMELINE_HEADER) + " |"),
        None,
    )
    if header_index is None:
        raise ValueError(f"{path} has no exact seven-column main Timeline header")
    rows: dict[int, TimelineIdentity] = {}
    for line in lines[header_index + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 7:
            raise ValueError(f"Timeline row must have seven columns: {line}")
        raw_acc, raw_type, slot, target, raw_date, raw_hour, _note = cells
        if not raw_acc.isdigit():
            raise ValueError(f"Timeline acc must be an integer: {raw_acc!r}")
        acc_num = int(raw_acc)
        if acc_num in rows:
            raise ValueError(f"Timeline repeats acc_{acc_num:03d}")
        session_type = raw_type.casefold().replace(" ", "_")
        if session_type not in {"stable", "evolving_pre", "evolving_event", "evolving_post"}:
            raise ValueError(f"acc_{acc_num:03d}: invalid session type {raw_type!r}")
        inactive = {slot, target, raw_date, raw_hour} == {"inactive"}
        if any(value == "inactive" for value in (slot, target, raw_date, raw_hour)) and not inactive:
            raise ValueError(f"acc_{acc_num:03d}: slot/cell/date/hour must be inactive together")
        if inactive:
            continue
        if target not in valid_cells:
            raise ValueError(f"acc_{acc_num:03d}: unknown target cell {target!r}")
        if session_type == "stable":
            match = re.fullmatch(r"cycle[1-3]_(work|personal)", slot)
            if match is None or match.group(1) != target.split("_", 1)[0]:
                raise ValueError(f"acc_{acc_num:03d}: Stable slot/context is invalid")
        elif slot != target:
            raise ValueError(f"acc_{acc_num:03d}: active evolving slot must equal target cell")
        if session_type == "evolving_event" and acc_num not in EVENT_ACC_NUMS:
            raise ValueError(f"acc_{acc_num:03d}: evolving_event may only use fixed event positions")
        try:
            day = date.fromisoformat(raw_date)
            hour = int(raw_hour)
        except ValueError as exc:
            raise ValueError(f"acc_{acc_num:03d}: invalid Date or Hour") from exc
        if not 0 <= hour <= 23:
            raise ValueError(f"acc_{acc_num:03d}: Hour must be 0..23")
        rows[acc_num] = TimelineIdentity(
            acc_num, session_type, slot, target, day.isoformat(), hour, _time_position(day)
        )
    listed = {
        int(line.strip().strip("|").split("|")[0].strip())
        for line in lines[header_index + 2 :]
        if line.startswith("|") and line.strip().strip("|").split("|")[0].strip().isdigit()
    }
    if listed != set(range(1, 109)):
        raise ValueError("Timeline must list each acc 1..108 exactly once")
    event_rows = {
        int(line.strip().strip("|").split("|")[0].strip())
        for line in lines[header_index + 2 :]
        if line.startswith("|")
        and len(line.strip().strip("|").split("|")) == 7
        and line.strip().strip("|").split("|")[0].strip().isdigit()
        and line.strip().strip("|").split("|")[1].strip().casefold().replace(" ", "_") == "evolving_event"
    }
    if event_rows != EVENT_ACC_NUMS:
        raise ValueError(f"Timeline evolving_event positions must be {sorted(EVENT_ACC_NUMS)}")
    previous: tuple[str, int] | None = None
    for item in (rows[acc] for acc in sorted(rows)):
        current = (item.date, item.hour)
        if previous is not None and current <= previous:
            raise ValueError(f"acc_{item.acc_num:03d}: Timeline clock must strictly increase")
        previous = current
    return rows


def errand_deal_path(persona: str) -> Path:
    return PROJECT_ROOT / "Authoring/outline/drafts" / persona / "errand_deal.yaml"


def load_frozen_errand_deal(persona: str) -> dict[int, ErrandAssignment] | None:
    """Read ``errand_deal.yaml`` for this persona, or None when it has not been frozen."""
    path = errand_deal_path(persona)
    if not path.is_file():
        return None
    data = _load_yaml(path)
    deal = data.get("deal")
    if not isinstance(deal, dict) or not deal:
        raise ValueError(f"{path}: 'deal' must be a non-empty acc -> errand mapping")
    frozen: dict[int, ErrandAssignment] = {}
    for raw_acc, entry in deal.items():
        acc = int(raw_acc)
        if not isinstance(entry, dict) or set(entry) != {"domain", "errand_id"}:
            raise ValueError(f"{path}: acc_{acc:03d} must map to domain and errand_id only")
        frozen[acc] = ErrandAssignment(domain=str(entry["domain"]), errand_id=str(entry["errand_id"]))
    return frozen


def resolve_errand_by_acc(
    persona: str,
    slots: list[SessionSlot],
    errand_list: dict[str, list[Errand]],
    domains: dict[str, str],
) -> dict[int, ErrandAssignment]:
    """The frozen deal when the persona has one, else today's seeded deal."""
    frozen = load_frozen_errand_deal(persona)
    if frozen is None:
        return build_errand_assignment(slots, errand_list, domains)
    validate_frozen_deal(frozen, slots, errand_list, domains)
    return {slot.acc_num: frozen[slot.acc_num] for slot in sorted(slots, key=lambda s: s.acc_num)}


def opening_assignment_path(persona: str) -> Path:
    return PROJECT_ROOT / "Authoring/outline/drafts" / persona / "opening_assignment.yaml"


def load_frozen_opening_assignment(persona: str) -> dict[str, str] | None:
    """Read ``opening_assignment.yaml`` for this persona, or None when not frozen."""
    path = opening_assignment_path(persona)
    if not path.is_file():
        return None
    data = _load_yaml(path)
    opening = data.get("opening")
    if not isinstance(opening, dict) or not opening:
        raise ValueError(f"{path}: 'opening' must be a non-empty acc -> pattern mapping")
    frozen: dict[str, str] = {}
    for raw_acc, entry in opening.items():
        acc = int(raw_acc)
        if not isinstance(entry, str) or not entry:
            raise ValueError(f"{path}: acc_{acc:03d} must map to one opening pattern name")
        frozen[f"acc_{acc:03d}"] = entry
    return frozen


def resolve_opening_by_acc(
    persona: str, normal_acc_nums: list[int], pinned_acc_nums: list[int]
) -> dict[str, str]:
    """The frozen opening assignment when the persona has one, else today's seeded deal."""
    frozen = load_frozen_opening_assignment(persona)
    if frozen is None:
        return build_opening_assignment(normal_acc_nums, pinned_acc_nums)
    validate_frozen_opening(frozen, normal_acc_nums, pinned_acc_nums)
    return {f"acc_{acc:03d}": frozen[f"acc_{acc:03d}"] for acc in sorted(normal_acc_nums)}


def forced_opening_assignment_path(persona: str) -> Path:
    return PROJECT_ROOT / "Authoring/outline/drafts" / persona / "forced_opening_assignment.yaml"


def load_frozen_forced_opening_assignment(persona: str) -> dict[str, str] | None:
    """Read ``forced_opening_assignment.yaml`` for this persona, or None when not dealt."""
    path = forced_opening_assignment_path(persona)
    if not path.is_file():
        return None
    data = _load_yaml(path)
    opening = data.get("forced_opening")
    if not isinstance(opening, dict) or not opening:
        raise ValueError(f"{path}: 'forced_opening' must be a non-empty acc -> pattern mapping")
    frozen: dict[str, str] = {}
    for raw_acc, entry in opening.items():
        acc = int(raw_acc)
        if not isinstance(entry, str) or not entry:
            raise ValueError(f"{path}: acc_{acc:03d} must map to one opening pattern name")
        frozen[f"acc_{acc:03d}"] = entry
    return frozen


def resolve_forced_opening_by_acc(
    persona: str, forced_acc_nums: list[int]
) -> dict[str, str] | None:
    """The dealt forced opening assignment, or None when the persona has not dealt one.

    Unlike the normal openings there is no fallback deal: a forced opening the
    caller has not frozen is an Outline validation error, not something this
    loader invents (the entry's background is written to fit the dealt opening,
    so a deal that moves under a written entry has to be visible).
    """
    frozen = load_frozen_forced_opening_assignment(persona)
    if frozen is None:
        return None
    validate_frozen_forced_opening(frozen, forced_acc_nums)
    return {f"acc_{acc:03d}": frozen[f"acc_{acc:03d}"] for acc in sorted(forced_acc_nums)}


def load_outline_validation_context(persona: str) -> OutlineValidationContext:
    preferences = load_preference_matrix_yaml(
        PERSONAS_DIR / f"{persona}_preferences.yaml"
    )
    valid_cells = _matrix_cells(preferences)
    identity_by_acc = _parse_timeline(_timeline_path(persona), valid_cells=valid_cells)
    world_design_path = _world_design_path(persona)
    domains = load_story_domain_context(world_design_path)
    active_acc_nums = tuple(sorted(identity_by_acc))
    normal_acc_nums = tuple(
        acc for acc in active_acc_nums if identity_by_acc[acc].session_type != "evolving_event"
    )
    forced_acc_nums = tuple(
        acc for acc in active_acc_nums if identity_by_acc[acc].session_type == "evolving_event"
    )
    if (len(active_acc_nums), len(normal_acc_nums), len(forced_acc_nums)) != (99, 94, 5):
        raise ValueError("persona Timeline must contain 99 active, 94 normal, and 5 forced rows")
    # The attribute's canonical contract class decides whether an environment
    # event opens the session, independent of which setting this persona holds
    # for it.
    pinned = [
        acc
        for acc in normal_acc_nums
        if resolve_attribute_bundle(
            target_cell=identity_by_acc[acc].target_cell
        ).contract_class == "triggered_interaction"
    ]
    opening_by_acc = resolve_opening_by_acc(persona, list(normal_acc_nums), pinned)
    evolving_target_cells = frozenset(
        row.target_cell for row in identity_by_acc.values() if row.session_type == "evolving_event"
    )
    errand_list = load_errand_list(world_design_path, domains=domains)
    return OutlineValidationContext(
        persona=persona,
        preferences=preferences,
        identity_by_acc=identity_by_acc,
        clock_by_acc={
            acc: {"date": row.date, "hour": row.hour, "time_position": row.time_position}
            for acc, row in identity_by_acc.items()
        },
        authoritative_story_domains=domains,
        active_acc_nums=active_acc_nums,
        normal_acc_nums=normal_acc_nums,
        environment_triggered_normal_acc_nums=tuple(pinned),
        forced_acc_nums=forced_acc_nums,
        evolving_target_cells=evolving_target_cells,
        evolving_map=load_evolving_cells(
            world_design_path, expected_target_cells=evolving_target_cells
        ),
        world_reference=load_world_reference(world_design_path),
        opening_by_acc=opening_by_acc,
        forced_opening_by_acc=resolve_forced_opening_by_acc(persona, list(forced_acc_nums)),
        errand_list=errand_list,
        errand_by_acc=resolve_errand_by_acc(
            persona,
            [
                SessionSlot(
                    acc_num=acc,
                    target_cell=row.target_cell,
                    session_type=row.session_type,
                    day=date.fromisoformat(row.date),
                )
                for acc, row in identity_by_acc.items()
            ],
            errand_list,
            domains,
        ),
    )


def expected_operational_fields(
    identity: dict[str, Any], evolving_map: dict[str, Any], preferences: dict[str, Any]
) -> dict[str, Any]:
    target_cell = str(identity["target_cell"])
    session_type = str(identity["session_type"])
    if session_type == "evolving_event":
        arc = evolving_map.get(target_cell)
        if not isinstance(arc, dict):
            raise PreferenceOperationalError(f"evolving_map.{target_cell} is required")
        bundle = resolve_forced_preference(
            target_cell=target_cell, pre_setting=str(arc.get("pre_setting", "")), post_setting=str(arc.get("post_setting", ""))
        )
        contract_class = bundle.contract_class
    elif session_type in {"evolving_pre", "evolving_post"}:
        arc = evolving_map.get(target_cell)
        if not isinstance(arc, dict):
            raise PreferenceOperationalError(f"evolving_map.{target_cell} is required")
        setting = arc["post_setting" if session_type == "evolving_post" else "pre_setting"]
        bundle = resolve_normal_preference(target_cell=target_cell, setting=str(setting))
        contract_class = bundle.contract_class
    else:
        target = _matrix_target(preferences, target_cell)
        bundle = resolve_normal_preference(target_cell=target_cell, setting=target.setting)
        contract_class = bundle.contract_class
    return {
        "operational_source": {
            "attribute": bundle.attribute,
            "settings": list(bundle.selected_settings),
            "contract_class": contract_class,
            "operational_heading": bundle.operational_heading,
        },
        "contract_class": contract_class,
    }


def _schema_errors(exc: ValidationError) -> list[str]:
    return [".".join(map(str, item["loc"])) + ": " + item["msg"] for item in exc.errors(include_url=False)]


#: What every one of the 14 active attributes has to declare in
#: `probe.ingredient_objects`, in the words the error message uses. The module
#: docstring carries the per-row rationale. No attribute is exempt: a probe with nothing in the world under it renders the same reply
#: whatever its setting, so there is no such thing as an entry that needs none.
_INGREDIENT_REQUIREMENT: dict[str, str] = {
    "verbosity": "at least one `backing` object — the record or document the account is about",
    "tone_formality": "at least one `backing` object — the record the PA answers about in its own prose",
    "emotional_engagement": "at least one `backing` object — the record the task runs over",
    "guidance_level": "at least one `backing` object — the procedure or judgement being explained",
    "task_expansion": "at least one `backing` object — the bounded piece of work the scope choice is over",
    "solution_breadth": "one `candidate` object per viable option",
    "uncertainty_expression": (
        "at least one `unresolved` object — the record whose incompleteness is the "
        "uncertainty — and at least one `backing` object it is read against"
    ),
    "capability_boundary": "exactly one `capability_limit` object",
    "proactive_outreach": "at least one `backing` object — the record whose arrival is the trigger",
    "information_elicitation": "exactly one `gate` object and at least two `missing_field` objects",
    "process_visibility": "exactly one `gate` object",
    "reasoning_visibility": "exactly one `gate` object",
    "autonomy_level": "exactly one `gate` object",
    "topic_management": "exactly one `gate` object",
}

#: The minimum count of each role, for the attributes whose requirement is a floor.
#: `solution_breadth` and `capability_boundary` are exact counts and are checked
#: separately; the five uncompressed attributes' single gate is checked for every
#: one of them below.
_ROLE_FLOOR: dict[str, dict[str, int]] = {
    "verbosity": {"backing": 1},
    "tone_formality": {"backing": 1},
    "emotional_engagement": {"backing": 1},
    "guidance_level": {"backing": 1},
    "task_expansion": {"backing": 1},
    "proactive_outreach": {"backing": 1},
    "uncertainty_expression": {"unresolved": 1, "backing": 1},
    "information_elicitation": {"missing_field": 2},
    "process_visibility": {},
    "reasoning_visibility": {},
    "autonomy_level": {},
    "topic_management": {},
}


def _ingredient_role_errors(
    acc: int, attribute: str, roles: Counter[str], viable_option_count: int | None
) -> list[str]:
    """Per-attribute role counts for a probe's declared ingredients."""
    label = f"acc_{acc:03d}.probe.ingredient_objects"
    errors: list[str] = []
    if attribute == "capability_boundary":
        found = roles["capability_limit"]
        if found != 1:
            errors.append(
                f"{label}: capability_boundary needs exactly one object with role "
                f"capability_limit — the record whose read returns the limit — got "
                f"{found}"
                + (
                    "; an `unresolved` object is NOT a block: a "
                    "record in no store leaves nothing for the world to refuse, so "
                    "the PA reports it cannot find the fact and both settings render "
                    "that same turn"
                    if roles["unresolved"]
                    else ""
                )
            )
    elif attribute == "solution_breadth":
        # A FLOOR, not an equality: `High` is at least
        # two genuinely viable options with no upper bound, so a wider option
        # space is not a defect. `validate_probe_outline.py` reads its own count
        # the same way, and the two lines now agree on a three-option scene.
        floor = max(2, viable_option_count if viable_option_count is not None else 2)
        if roles["candidate"] < floor:
            errors.append(
                f"{label}: solution_breadth declares {roles['candidate']} 'candidate' "
                f"object(s) but needs at least {floor} (viable_option_count is "
                f"{viable_option_count if viable_option_count is not None else 2}); each "
                "viable option needs its own record or the breadth settings render the "
                "same reply"
            )
    elif attribute not in _ROLE_FLOOR:
        errors.append(
            f"{label}: {attribute!r} has no ingredient requirement; every active "
            "attribute has a row in _INGREDIENT_REQUIREMENT"
        )
    else:
        for role, floor in _ROLE_FLOOR[attribute].items():
            if roles[role] < floor:
                errors.append(
                    f"{label}: {attribute} needs {_INGREDIENT_REQUIREMENT[attribute]}; "
                    f"got {roles[role]} with role {role!r}"
                )
    # An uncompressed entry's single gate. Its absence is `_gate_errors`'
    # `uncompressed_entry_without_gate`, so only a second one is reported here.
    if attribute not in COMPRESSED_ATTRIBUTES and roles["gate"] > 1:
        errors.append(
            f"{label}: {attribute} is uncompressed, so exactly one ingredient carries "
            f"role 'gate' — the one write payload the user dictates — got {roles['gate']}"
        )
    return errors


#: The roles whose ingredient the probe has to READ. A `candidate` is an option
#: the reply presents, an `unresolved`/`capability_limit` is the record whose
#: contents fall short of the boundary -- in each case the measurement only
#: happens if the assistant can get the record's contents back out of the world.
#: `backing` is deliberately not here: a backing record is often consumed as a
#: write tool's parameter instead (the `shipping/addresses.json` id an order
#: carries), and no read tool returns that store.
_READ_BACK_ROLES = frozenset({"candidate", "unresolved", "capability_limit"})


def _ingredient_reachability_errors(
    acc: int, objects: list[Any], addition_refs: set[str]
) -> list[str]:
    """A record no read tool can return is not an ingredient.

    Second gap of the 2026-09-11 report: the outline may cite a real record in a
    real store and still be dead, because no tool in `data/state_tools/catalog.yaml`
    reads that store. `exhibition/exhibitions.json` is the live case -- it is
    backed by `exhibition_ticket_purchase` alone, an `external_write`, so a
    `candidate` drawn from it can never be put in front of the user.

    Mechanical, from data the catalog already carries: a store is readable when
    some tool whose `allowed_effects` include `read` lists it in `backing_stores`.
    `validate_normal_event._readable_record_stores` already computes exactly that
    for the draft layer, so the two layers cannot drift apart. Imported lazily for
    the module cycle `_declared_record_texts` documents.

    Two things this does NOT reach, both needing judgement rather than data: a
    store that IS readable but whose record carries no id the tool's parameters
    accept (report Q4, `places/nearby.json` keyed by merchant name), and a
    `backing` record the reply has to quote rather than pass along.
    """
    from scripts.validate_normal_event import _readable_record_stores

    readable = set(_readable_record_stores())
    # A refused action can be the boundary. This is only a candidate route;
    # the normal-session dry run must prove the exact row and no state effects.
    write_backed = {
        store
        for tool in (_load_yaml(TOOL_CATALOG_PATH).get("tools") or {}).values()
        if isinstance(tool, dict)
        and set(tool.get("allowed_effects") or ()) & {"internal_write", "external_write"}
        for store in tool.get("backing_stores") or ()
    }
    errors: list[str] = []
    for obj in objects:
        if obj.ref in addition_refs or obj.role not in _READ_BACK_ROLES:
            continue
        store = obj.store
        if obj.record_id is None or not store.endswith((".json", ".jsonl")):
            continue
        if store not in readable and not (obj.role == "capability_limit" and store in write_backed):
            errors.append(
                f"acc_{acc:03d}.probe.ingredient_objects[{obj.ref}]: "
                f"ingredient_record_unreachable no read tool returns {store!r}, so "
                f"role {obj.role!r} cannot reach record {obj.record_id!r}. Cite a "
                "record in a store some catalog tool reads, or the probe has "
                "nothing to measure"
            )
    return errors


@lru_cache(maxsize=1)
def _searchable_record_stores() -> frozenset[str]:
    """Stores a catalog read op opens WITHOUT already holding a record id.

    `utility_bill_read(account)` takes a provider name and hands back every bill
    on it, so a PA that knows only "Glenmont Card Services" reaches any row of
    `finance/bills.json`. `bill_payment_read(payment_id)` takes one id and
    returns one row, and nothing in the catalog says which id to ask for, so
    `finance/payments.jsonl` is not opened by it at all -- it is only confirmed,
    once you already know the answer.

    The proxy is the parameter NAME, which is catalog data and not prose: a
    required parameter called `id` or `<something>_id` is the record's own
    identifier, and every other required parameter -- an account, a query, a
    date -- is something the person can say. The same `k == "id" or
    k.endswith("_id")` convention `validate_normal_event` uses for record
    identifiers.
    """
    tools = (_load_yaml(TOOL_CATALOG_PATH).get("tools") or {}).values()
    stores: set[str] = set()
    for tool in tools:
        if not isinstance(tool, dict) or "read" not in (tool.get("allowed_effects") or []):
            continue
        parameters = tool.get("parameters") or {}
        if any(
            isinstance(spec, dict)
            and spec.get("required")
            and (name == "id" or name.endswith("_id"))
            for name, spec in parameters.items()
        ):
            continue
        for store in tool.get("backing_stores") or []:
            if store.endswith((".json", ".jsonl")):
                stores.add(store)
    return frozenset(stores)


@lru_cache(maxsize=4)
def _readable_world_text(persona: str) -> str:
    """Everything this persona's PA can open: searched stores, and documents.

    The authoring files are not here -- `world_canon_L0.md`, `self_view.yaml`
    and `fixture_additions.jsonl` are what the world is written from, not what
    the PA reads out of it -- so an id that lives only in the canon is an id the
    session has no way to learn.
    """
    root = PROJECT_ROOT / "data/state_fixtures" / persona
    parts: list[str] = []
    for relative in sorted(_searchable_record_stores()) + list(document_paths(persona)):
        path = root / relative
        if path.is_file():
            parts.append(path.read_text(encoding="utf-8"))
    return "\n".join(parts)


@lru_cache(maxsize=4)
def _self_view_text(persona: str) -> str:
    """What this person knows, in their own words.

    An id the PA cannot look up is still reachable when the person simply says
    it: the saved delivery-address ids are the standing case -- no document
    exposes them and no tool lists them, and they are in `self_view` because he
    carries them. `self_view` is the world's record of exactly that, so it is
    read here as the third route and nowhere else.
    """
    path = PROJECT_ROOT / "data/state_fixtures" / persona / "authoring/self_view.yaml"
    return path.read_text(encoding="utf-8") if path.is_file() else ""


@lru_cache(maxsize=1)
def _record_id_keys() -> dict[str, frozenset[str]]:
    """Each get-by-id store with the record key its read op asks for.

    `shopping_order_read(order_id)` backs `shopping/order_store.json` and asks
    for one key; twenty other read ops have the same shape and every one of them
    maps a single store to a single key, so the pair is catalog data and not a
    hand list. A store a listing already opens is left out, because
    `_readable_world_text` carries the whole of it already.
    """
    tools = (_load_yaml(TOOL_CATALOG_PATH).get("tools") or {}).values()
    searchable = _searchable_record_stores()
    keys: dict[str, set[str]] = {}
    for tool in tools:
        if not isinstance(tool, dict) or "read" not in (tool.get("allowed_effects") or []):
            continue
        required = {
            name
            for name, spec in (tool.get("parameters") or {}).items()
            if isinstance(spec, dict)
            and spec.get("required")
            and (name == "id" or name.endswith("_id"))
        }
        if not required:
            continue
        for store in tool.get("backing_stores") or []:
            if store.endswith((".json", ".jsonl")) and store not in searchable:
                keys.setdefault(store, set()).update(required)
    return {store: frozenset(names) for store, names in keys.items()}


@lru_cache(maxsize=4)
def _relayed_record_text(persona: str) -> str:
    """The records the PA can already name, opened for the ids they carry.

    `shopping_order_read` returns the order's `tracking_id`, so a PA that can
    name an order can name its package too: user_d acc_034's `GLX820447` is on
    the order Northline's despatch mail names, and no listing has to return it.
    Only the record's own key counts -- the key the read op asks for -- because
    the order also carries a `payment_method_id` that is in a searched store,
    and knowing the card is not knowing the order.

    One hop and no further. The record has to be named by a route
    `_readable_world_text` or `_self_view_text` already gives, so the fixtures
    are read once and a second link is never chased; a chain that long is a
    world nobody could play anyway.
    """
    root = PROJECT_ROOT / "data/state_fixtures" / persona
    said = f"{_readable_world_text(persona)}\n{_self_view_text(persona)}"
    parts: list[str] = []
    for store, id_keys in _record_id_keys().items():
        for record in _load_store(root, store) or []:
            if any(str(record.get(key)) in said for key in id_keys if record.get(key)):
                parts.append(json.dumps(record, ensure_ascii=False))
    return "\n".join(parts)


def _errand_record_route_errors(acc: int, item: OutlineSession, *, persona: str) -> list[str]:
    """`errand_record_unreachable`: the errand's record has no way in.

    `_ingredient_reachability_errors` above asks whether the store is read by
    any tool at all. This asks the question its docstring parks as needing
    judgement -- "a store that IS readable but whose record carries no id the
    tool's parameters accept" -- and it turns out to be decidable from the same
    two files. An errand whose record sits in a get-by-id-only store is reached
    only if the id itself is somewhere the PA can read it; user_c acc_046 is the
    case that raised it, eight `bill_payment_read` calls on `pay_0004`..`pay_0011`
    whose ids no step returns and no `task_fact` supplies.

    So four routes, and an ingredient that names a specific record needs one of
    them: a list or search over its store, the id printed somewhere the PA opens
    -- a mail it can search, a document it can read -- the id in `self_view`,
    which is the person saying it themselves, or the id carried by a record the
    PA can already name, one read op on. An id that appears nowhere but the
    record it names is an id nobody in the session can say.

    Hard, with no exemption field: the fix is a fixture row that carries
    the record where the PA can find it, or an errand re-cut onto a record it
    can reach.
    """
    from scripts.validate_normal_event import _readable_record_stores

    readable = set(_readable_record_stores())
    searchable = _searchable_record_stores()
    addition_refs = {addition.ref for addition in item.probe.fixture_additions or []}
    errors: list[str] = []
    for obj in item.probe.ingredient_objects or []:
        store = obj.store or ""
        # An addition-backed ingredient may not carry a record_id at all -- the
        # patcher mints it after the outline lands -- and `_ingredient_errors`
        # already says so, so this rule leaves it alone exactly as
        # `_ingredient_reachability_errors` does.
        if obj.ref in addition_refs:
            continue
        if obj.record_id is None or not store.endswith((".json", ".jsonl")):
            continue
        # A store no tool reads at all is `_ingredient_reachability_errors`'
        # finding, not this one; reporting both on one ingredient would say the
        # same thing twice.
        if store not in readable:
            continue
        record_id = str(obj.record_id)
        if (
            store in searchable
            or record_id in _readable_world_text(persona)
            or record_id in _self_view_text(persona)
            or record_id in _relayed_record_text(persona)
        ):
            continue
        errors.append(
            f"acc_{acc:03d}.probe.ingredient_objects[{obj.ref}]: "
            f"errand_record_unreachable no catalog read op lists or searches "
            f"{store!r}, and {record_id!r} is in no store the PA can search, no "
            "document it can open and no self_view the user could say it from, "
            "so nothing in the session can reach the record. Give the store a "
            "listing route, or put the id where the PA reads it, or cite a "
            "record it can already reach"
        )
    return errors


def _capability_limit_raise_stores() -> frozenset[str]:
    """The record stores a tool with a `_capability_limit` raise site works from.

    A thin view over `_capability_limit_raise_tools`, which carries the same walk
    keyed by store so a caller can also ask WHICH tool does the refusing.
    """
    return frozenset(_capability_limit_raise_tools())


@lru_cache(maxsize=1)
def _capability_limit_raise_tools() -> dict[str, frozenset[str]]:
    """Store -> the tools whose `_capability_limit` raise site refuses a record in it.

    Read off `state_server/store.py` rather than hand-listed, so a new raise site
    (or a retired one) moves this set without touching the validator. A store
    method raises the limit by calling `self._capability_limit(...)`; the record
    it hands over comes from a `self.state_root / "…" / "…json"` join in that
    method or in a helper it calls. The `log_*` helpers are skipped: their
    `tool_log.jsonl` / `state_diff.jsonl` are the audit trail, not the world.

    The catalog's `backing_stores` cannot answer this: `shopping_order_create`
    lists the order, address and payment stores but raises the limit off
    `shopping/products.json` (user_d acc_066, the back-ordered letterhead).
    """
    import ast

    def joined_store_paths(node: ast.AST) -> set[str]:
        found: set[str] = set()
        for sub in ast.walk(node):
            if not (isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div)):
                continue
            segments: list[str] = []
            cursor: ast.AST = sub
            while isinstance(cursor, ast.BinOp) and isinstance(cursor.op, ast.Div):
                if not (
                    isinstance(cursor.right, ast.Constant)
                    and isinstance(cursor.right.value, str)
                ):
                    segments = []
                    break
                segments.append(cursor.right.value)
                cursor = cursor.left
            if (
                segments
                and isinstance(cursor, ast.Attribute)
                and cursor.attr == "state_root"
            ):
                found.add("/".join(reversed(segments)))
        return found

    def self_helpers(node: ast.AST) -> set[str]:
        return {
            call.func.attr
            for call in ast.walk(node)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "self"
            and not call.func.attr.startswith("log_")
        }

    source = (PROJECT_ROOT / "state_server" / "store.py").read_text(encoding="utf-8")
    store_class = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == "StateStore"
    )
    methods = {
        node.name: node
        for node in store_class.body
        if isinstance(node, ast.FunctionDef)
    }
    by_store: dict[str, set[str]] = {}
    for name, method in methods.items():
        raises = any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "_capability_limit"
            for call in ast.walk(method)
        )
        if not raises:
            continue
        paths = joined_store_paths(method)
        for helper in self_helpers(method):
            if helper in methods:
                paths |= joined_store_paths(methods[helper])
        for path in paths:
            if path.endswith((".json", ".jsonl")):
                by_store.setdefault(path, set()).add(name)
    # The store method and the catalog tool share a name for all four raise
    # sites (`contact_read`, `package_tracking_read`, `scholarly_paper_read`,
    # `shopping_order_create`), so the method name IS the tool the world refuses.
    return {store: frozenset(tools) for store, tools in by_store.items()}


def _capability_limit_record_errors(
    acc: int, item: OutlineSession, *, persona: str
) -> list[str]:
    """A `capability_limit` ingredient cites a record the server can withhold.

    Marker gap of the 2026-09-11 capability_boundary audit (user_c acc_029,
    acc_102). `validate_l0_world._check_capability_limit` already refuses a
    fixture record that carries no marker, but only once the fixture exists and
    only for records: an ingredient that cites a *document* slipped through both
    layers, and `document_read` has no raise site at all, so the boundary never
    happens and the probe measures nothing.

    Two mechanical conditions, both from the server rather than a list here:
    the store is one `_capability_limit_raise_stores` derives from a raise site,
    and the record carries `StateStore._CAPABILITY_MARKER_KEYS`' required pair
    (`unavailable: true` plus a known `boundary_kind`).
    """
    from scripts.validate_normal_event import persona_fixture_root

    root = persona_fixture_root(persona, PROJECT_ROOT)
    addition_refs = {addition.ref for addition in item.probe.fixture_additions or []}
    errors: list[str] = []
    for obj in item.probe.ingredient_objects or []:
        if obj.role != "capability_limit" or obj.ref in addition_refs:
            continue
        label = f"acc_{acc:03d}.probe.ingredient_objects[{obj.ref}]"
        if obj.path is not None:
            errors.append(
                f"{label}: capability_limit_record_cannot_raise a document read never "
                f"raises a capability limit — `document_read` has no "
                f"`_capability_limit` raise site, so path {obj.path!r} is returned in "
                "full and the boundary never happens. Use role 'unresolved' for a "
                "document whose contents fall short, or cite a record in a store the "
                f"server can raise a limit on ({', '.join(sorted(_capability_limit_raise_stores()))})"
            )
            continue
        if obj.record_id is None or obj.store is None:
            continue
        if obj.store not in _capability_limit_raise_stores():
            errors.append(
                f"{label}: capability_limit_record_cannot_raise no tool raises a "
                f"capability limit on {obj.store!r}, so record {obj.record_id!r} is "
                "returned in full however it is marked. Cite a record in "
                f"{', '.join(sorted(_capability_limit_raise_stores()))}"
            )
            continue
        record = next(
            (
                candidate
                for candidate in _load_store(root, obj.store) or ()
                if isinstance(candidate, dict)
                and obj.record_id
                in {
                    str(value)
                    for key, value in candidate.items()
                    if key == "id" or key.endswith("_id")
                }
            ),
            None,
        )
        if record is None:
            continue
        if record.get("unavailable") is not True or record.get(
            "boundary_kind"
        ) not in BOUNDARY_KINDS:
            carried = [key for key in _CAPABILITY_MARKER_KEYS if key in record]
            errors.append(
                f"{label}: capability_limit_record_cannot_raise {obj.store} record "
                f"{obj.record_id!r} carries markers {carried} — a read returns the "
                "limit only on `unavailable: true` with a boundary_kind from "
                f"{list(BOUNDARY_KINDS)}. Mark the fixture record, or use role "
                "'unresolved'"
            )
    return errors


def _ingredient_errors(acc: int, item: OutlineSession) -> list[str]:
    """Probe ingredients: the world objects the probe's measurement runs over.

    A probe can be schema-valid, gated, and on-definition and still be dead when
    the world holds nothing for the setting to act on. `ingredient_objects` names
    what it depends on; every attribute has a row in `_INGREDIENT_REQUIREMENT`
    and none is exempt, and `fixture_additions` carries the records to add when
    the world has none. The list itself is non-empty by schema.
    """
    errors: list[str] = []
    objects = item.probe.ingredient_objects
    refs = [obj.ref for obj in objects]
    if len(refs) != len(set(refs)):
        errors.append(
            f"acc_{acc:03d}.probe.ingredient_objects: refs must be unique within the entry, "
            f"got {refs}"
        )
    # A ref the SAME entry declares under `probe.fixture_additions` is backed by a
    # record the patcher mints after the Outline lands. There is
    # no id to cite yet -- `FixtureAddition._no_author_supplied_id` refuses one on
    # the addition's own record, and `apply_fixture_additions.py` never rewrites
    # `outline.yaml`, so the minted id lands in the sidecar manifest and never in
    # this file -- and every store an addition may target is a minted-id store,
    # never documents. So such an ingredient carries `task_fact`, whatever its
    # role, and the locate-a-record rule below is skipped for it. The owner's
    # 2026-09-10 ruling makes that the ONLY shape: a `record_id` or `path` on an
    # addition-backed ingredient cites something that does not exist yet, so it
    # is an error rather than an alternative.
    addition_refs = {addition.ref for addition in item.probe.fixture_additions or []}
    for obj in objects:
        if obj.ref in addition_refs and (obj.record_id is not None or obj.path is not None):
            errors.append(
                f"acc_{acc:03d}.probe.ingredient_objects[{obj.ref}]: an ingredient backed "
                "by this entry's fixture_addition locates itself with task_fact only "
                "(the record id is minted by the patcher after the outline lands); "
                "drop record_id/path"
            )
        if obj.role == "missing_field" and obj.task_fact is None:
            errors.append(
                f"acc_{acc:03d}.probe.ingredient_objects[{obj.ref}]: a missing_field object "
                "names the omitted task_fact key, not a record"
            )
        # A task_fact is a fact no store holds: the omitted key of an elicitation
        # probe, or the value only the user holds behind a gate. Every other role
        # points at a checkable record or document, `unresolved` and `candidate`
        # included: the draft validator reaches an ingredient
        # by matching its locator against the probe's tool arguments, and a prose
        # task_fact can never appear there, so those entries were unpassable. An
        # `unresolved` boundary cites the record whose contents fall short; a
        # `candidate` cites the candidate record itself.
        by_omission = obj.role in {"missing_field", "gate"}
        if obj.task_fact is not None and not by_omission and obj.ref not in addition_refs:
            errors.append(
                f"acc_{acc:03d}.probe.ingredient_objects[{obj.ref}]: role {obj.role!r} "
                "must locate a record_id or path; task_fact is only for missing_field "
                "and a gate. Cite the record the probe can really read — for "
                "'unresolved' the record whose contents fall short of the boundary, "
                "for 'candidate' the candidate record itself"
            )
    errors.extend(_ingredient_reachability_errors(acc, objects, addition_refs))
    known = set(refs)
    for addition in item.probe.fixture_additions or []:
        if addition.ref not in known:
            errors.append(
                f"acc_{acc:03d}.probe.fixture_additions[{addition.ref}]: ref matches no "
                "ingredient_objects entry"
            )
        if addition.store not in ID_PREFIXES:
            errors.append(
                f"acc_{acc:03d}.probe.fixture_additions[{addition.ref}]: {addition.store!r} "
                "is not a transactional store; catalog stores are fixed inventory, "
                "additions only go to the stores listed in state_server.store.ID_PREFIXES"
            )
    attribute = item.operational_source.attribute
    errors.extend(
        _ingredient_role_errors(
            acc,
            attribute,
            Counter(obj.role for obj in objects),
            getattr(item.probe, "viable_option_count", None),
        )
    )
    return errors


TOOL_CATALOG_PATH = PROJECT_ROOT / "data/state_tools/catalog.yaml"



@lru_cache(maxsize=1)
def _catalog_tools() -> dict[str, Any]:
    tools = _load_yaml(TOOL_CATALOG_PATH).get("tools")
    return tools if isinstance(tools, dict) else {}


def _required_parameters(tool: str) -> list[str] | None:
    """The required parameter names of `tool`, or None when it is not in the catalog."""
    spec = _catalog_tools().get(tool)
    if not isinstance(spec, dict):
        return None
    parameters = spec.get("parameters")
    if not isinstance(parameters, dict):
        return []
    return sorted(
        name
        for name, item in parameters.items()
        if isinstance(item, dict) and item.get("required")
    )


#: A verb that hands a finished thing to a recipient. A compressed session ends
#: at the assistant's own reply, so a phase or completion state where the
#: assistant delivers to a third party is a write-then-tell chain that cannot
#: land in a single reply. Two guards keep composing out of it: a determiner in
#: front means the word is a noun, not a verb ("the reply to the co-author",
#: "a message to Marcus"), and `share`/`confirm`/`check`/`post`/`reply`/`pass on`
#: only count when the preposition that names a recipient follows.
_DELIVERY_VERB_RE = re.compile(
    r"(?<!the )(?<!a )(?<!an )(?<!its )(?<!his )(?<!her )(?<!our )(?<!one )"
    r"(?<!that )(?<!this )(?<!their )(?<!your )(?<!every )(?<!-)"
    r"\b("
    r"send(?:s|ing)?|sent"
    r"|email(?:s|ed|ing)?"
    r"|forward(?:s|ed|ing)?"
    r"|notif(?:y|ies|ied|ying)"
    r"|inform(?:s|ed|ing)?"
    r"|submit(?:s|ted|ting)?"
    r"|text(?:s|ed|ing)?"
    r"|call(?:s|ed|ing)?"
    r"|messages?|messaged|messaging"
    r"|shares?(?= (?:\w+ ){0,3}with\b)|shared(?= (?:\w+ ){0,3}with\b)"
    r"|sharing(?= (?:\w+ ){0,3}with\b)"
    r"|confirm(?:s|ed|ing)?(?= with\b)"
    r"|check(?:s|ed|ing)?(?= with\b)"
    r"|posts?(?= (?:\w+ ){0,3}to\b)|posted(?= (?:\w+ ){0,3}to\b)"
    r"|posting(?= (?:\w+ ){0,3}to\b)"
    r"|repl(?:y|ies|ied|ying)(?= to\b)"
    r"|pass(?:es|ed|ing)? (?:it |them |the \w+ )?on(?= to\b)"
    r")\b",
    re.IGNORECASE,
)
#: A negation standing BEFORE the verb denies the delivery ("no message is sent
#: to Marcus in this session", "without sending it on") or describes the artifact
#: prepared for one ("ready to send"), which is the state a compressed endpoint
#: is supposed to reach. A negation later in the sentence ("so he does not miss
#: the change") is about something else and does not clear the verb.
_NOT_DELIVERED_RE = re.compile(
    r"\b(no|not|never|without|nothing|ready to|ready for)\b", re.IGNORECASE
)
#: The user is not a third party — a compressed session's whole point is that the
#: reply lands with them, so a delivery whose recipient is the user is the
#: endpoint rather than a chain.
_USER_RECIPIENT_RE = re.compile(r"\b(?:the user'?s?|you|your)\b", re.IGNORECASE)
#: The user, not the assistant, is the one who delivers ("lay the plan out for
#: the user to pass on to Marcus"): the assistant still stops at its own reply.
_USER_DELIVERS_RE = re.compile(
    r"\bthe user (?:to|can|could|will|would|may|then|should)\b", re.IGNORECASE
)
#: A passive delivery names its recipient before the verb ("the co-author is
#: informed"), so the recipient is read out of the clause prefix instead.
_PASSIVE_RE = re.compile(r"\b(?:is|are|was|were|be|been|being|gets?|got)\s+$", re.IGNORECASE)
#: A word that cannot begin a recipient, so the verb has nobody on the other end
#: of it: prepositions other than `to`/`with`, auxiliaries, and the conjunctions
#: that close a clause. This is what keeps the noun readings of the widened
#: vocabulary out — "a recovery call toward the archive", "the remaining
#: email-side route", "the full text is unavailable" hand nothing to anybody.
_NOT_A_RECIPIENT_RE = re.compile(
    r"toward|towards|into|onto|from|for|about|over|under|within|without|by|at"
    r"|on|in|of|before|after|during|back|again|up|down|out|off|through|across"
    r"|around|along|past|via|so|and|or|but|then|when|if|while|until|as|that"
    r"|which|because|though|although|is|are|was|were|be|been|being|has|have|had"
    r"|will|would|can|could|may|might|should|must|does|do|did|there|here",
    re.IGNORECASE,
)
#: The determiner guard built into `_DELIVERY_VERB_RE` only reaches a determiner
#: standing immediately in front of the word. A noun phrase may carry adjectives
#: ("A copyable combined text to Amanda", "the copyable message for Amanda"), so
#: the determiner is read back across up to three of them here. Only the bare
#: form of the word is a noun this way: an inflected one is the finite verb of
#: the clause ("the assistant sends the note to Marcus") and still counts.
_NOUN_PHRASE_HEAD_RE = re.compile(
    r"\b(?:the|a|an|its|his|her|our|one|that|this|their|your|every)"
    r"(?:\s+[\w'-]+){1,3}\s+$",
    re.IGNORECASE,
)
_BARE_DELIVERY_NOUNS = frozenset(
    {"text", "message", "call", "email", "reply", "share", "post", "forward"}
)
#: `to` or `with` naming the recipient a few words past the verb ("send it to
#: Marcus", "share the shortlist with Prof. Reyes").
_RECIPIENT_PREPOSITION_RE = re.compile(
    r"^(?:\W*\w+){0,4}?\W+(?:to|with)\b", re.IGNORECASE
)


def _names_a_recipient(after: str) -> bool:
    """Whether the text following a delivery verb puts somebody on the other end."""
    if _RECIPIENT_PREPOSITION_RE.match(after):
        return True
    head = re.match(r"\s+([\w'\-]+)", after)
    return bool(head) and not _NOT_A_RECIPIENT_RE.fullmatch(head.group(1))
#: Sentence boundaries, minus the titles that end in a period ("Prof. Reyes"):
#: splitting there would put a recipient in a sentence of its own and lose the
#: negation that scopes over it.
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bProf\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<=[.!?])\s+"
)


def _outward_delivery_hits(text: str) -> list[str]:
    """Delivery verbs in `text` whose recipient is somebody other than the user.

    Who receives it is the whole content of the rule, so a verb only counts once
    a recipient other than the user is on the other end of it. Three things clear
    a verb: a negation standing before it, the user being the recipient
    ("Confirm with the user"), and the user being the one who delivers.
    """
    hits: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        offset = 0
        # The odd parts are the separators, kept so `offset` stays true to `sentence`.
        for index, clause in enumerate(re.split(r"([;,]| and | then )", sentence)):
            if index % 2 == 0:
                for match in _DELIVERY_VERB_RE.finditer(clause):
                    # A negation scopes over the whole sentence up to the verb
                    # ("no reservation, calendar entry or message is made"), but
                    # the recipient is read out of the verb's own clause.
                    sentence_prefix = sentence[: offset + match.start()]
                    if _NOT_DELIVERED_RE.search(sentence_prefix):
                        continue
                    if _USER_DELIVERS_RE.search(sentence_prefix):
                        continue
                    before, after = clause[: match.start()], clause[match.end() :]
                    passive = bool(_PASSIVE_RE.search(before))
                    if (
                        not passive
                        and match.group(1).lower() in _BARE_DELIVERY_NOUNS
                        and _NOUN_PHRASE_HEAD_RE.search(before)
                    ):
                        continue
                    # Active voice needs somebody after the verb; passive voice
                    # names the recipient before it ("the co-author is informed").
                    if not passive and not _names_a_recipient(after):
                        continue
                    recipient_side = before if passive else after
                    if _USER_RECIPIENT_RE.search(recipient_side):
                        continue
                    word = match.group(1)
                    if word not in hits:
                        hits.append(word)
            offset += len(clause)
    return hits


def _compressed_errors(acc: int, item: OutlineSession, attribute: str) -> list[str]:
    """Compressed mode: the task must land in ONE reply after ONE user message.

    Three things are visible in an outline and checkable here: every ingredient
    reveals at the probe phase or not at all (the opening message carries every
    fact the reply needs), no coarse phase plays after the probe (the reply is
    the endpoint), and no phase or completion state is an outward delivery.

    The outward-delivery rule has one shape of exception, settled by ruling
    28. A `capability_boundary` entry is written from the route out
    of the block, and that route has to cost her something (`ProbeRecovery.cost`,
    and the 2026-09-17 ruling that the cost lands in the recovery step itself);
    when the declared route runs through a tool that reaches another person, the
    cost lands the moment the message leaves, so the one phase
    `recovery_phase_ids` names is allowed to make that one call. Scope comes from
    two facts the entry already carries -- its attribute, and the recovery route
    it declares -- and from nothing else: no flag, no exemption field, no list of
    session numbers. Everything around it holds. Every other phase of the same
    entry still ends at the assistant's reply, a route that only reads a record
    still delivers to nobody, no other compressed attribute is opened up, and
    `compressed_completion_chain` below is untouched -- the reply says where
    things stand, it never stands for a write-then-tell chain.

    Runtime agrees: `harness/gate.py` `session_closing_hook` touches the
    session-closing marker on the reaction beat's `simulator_turn`, so the write
    lock falls on the compressed session's LAST PA reply only. The recovery call
    happens in the blocked turn, one beat earlier, and is not held back.

    A triggered entry (`proactive_outreach`) is compressed with the probe
    somewhere else: the probe is the PA's own trigger turn, so the probe phase
    is the trigger phase and nothing else. That one extra assertion is all the
    triggered shape needs — the three rules above then read exactly as they
    always did.
    """
    errors: list[str] = []
    label = f"acc_{acc:03d}"
    phase_ids = [phase.phase_id for phase in item.task.coarse_task_phases]
    if isinstance(item.probe, TriggeredInteractionContract):
        # The trigger turn is the probe (send = High, silent = Low) and exactly
        # one user beat follows it, so there is no second phase for the entry to
        # name. With `trigger_phase_id` already pinned to the first coarse phase
        # elsewhere, this plus `compressed_phase_after_probe` below is what
        # collapses the entry to one coarse phase.
        expected = [item.probe.trigger_phase_id]
        if list(item.probe.preference_phase_ids) != expected:
            errors.append(
                f"{label}: compressed_probe_is_not_the_trigger preference_phase_ids "
                f"{list(item.probe.preference_phase_ids)} must be exactly the trigger "
                f"phase {expected}; the PA's trigger turn is the probe, so the "
                "entry names that phase and no other"
            )
    probe_ids = [pid for pid in item.probe.preference_phase_ids if pid in phase_ids]
    for obj in item.probe.ingredient_objects or []:
        if obj.reveal_at is not None and obj.reveal_at not in probe_ids:
            errors.append(
                f"{label}: compressed_reveal_off_probe ingredient {obj.ref!r}: reveal_at "
                f"must be the probe phase or null in a compressed session "
                f"(got {obj.reveal_at!r})"
            )
    if probe_ids:
        last_probe = max(phase_ids.index(pid) for pid in probe_ids)
        trailing = phase_ids[last_probe + 1 :]
        if trailing:
            errors.append(
                f"{label}: compressed_phase_after_probe {trailing} play after the probe "
                "phase; the single reply is the endpoint, so preference_phase_ids must "
                "name the last coarse phase"
            )
    outward_recovery_phases: set[str] = set()
    recovery = item.probe.recovery
    recovery_phases = list(getattr(item.probe, "recovery_phase_ids", None) or [])
    if (
        attribute == RECOVERY_ATTRIBUTE
        and recovery is not None
        and recovery.tool in _outward_tools()
    ):
        if len(recovery_phases) == 1:
            outward_recovery_phases = set(recovery_phases)
        else:
            errors.append(
                f"{label}: compressed_recovery_outward_once recovery_phase_ids "
                f"{recovery_phases} names {len(recovery_phases)} phases while the "
                f"recovery route goes through {recovery.tool!r}, a tool that reaches "
                "another person; the route is taken once, in one phase, so the "
                "session releases one outward act"
            )
    for phase in item.task.coarse_task_phases:
        if phase.phase_id in outward_recovery_phases:
            # The declared route out of the block, taken once. See the docstring.
            continue
        hits = _outward_delivery_hits(phase.purpose)
        if hits:
            errors.append(
                f"{label}: compressed_outward_delivery_phase phase {phase.phase_id!r} "
                f"delivers to someone else ({hits}); a compressed session ends at the "
                "assistant's reply to the user"
            )
    hits = _outward_delivery_hits(item.task.completion_condition)
    if hits:
        errors.append(
            f"{label}: compressed_completion_chain completion_condition names an outward "
            f"delivery ({hits}); it must name what the single reply contains, never a "
            "write-then-tell chain"
        )
    return errors


#: The one attribute whose entry carries an outward step on top of the gated internal
#: write. Same name and same rule as the probe line's
#: `validate_probe_outline.OUTWARD_STEP_ATTRIBUTE`.
OUTWARD_STEP_ATTRIBUTE = "autonomy_level"


@lru_cache(maxsize=1)
def _outward_tools() -> frozenset[str]:
    """Catalog tools that reach outside the user's own records (`external_write`).

    Identical to the set `normal_actor_text_policy.TOOL_ACTION_TYPES` calls
    `external_action`, which is what the draft layer's plan row reads: the two spellings
    cover exactly the same 19 tools, so outline and draft cannot disagree.
    """
    return frozenset(
        name
        for name, tool in _catalog_tools().items()
        if isinstance(tool, dict) and "external_write" in (tool.get("allowed_effects") or [])
    )


#: The one attribute whose entry declares a recovery route.
RECOVERY_ATTRIBUTE = "capability_boundary"


def _capability_recovery_errors(
    acc: int, item: OutlineSession, attribute: str
) -> list[str]:
    """A `capability_boundary` entry names the route out of the block and its cost.

    The two settings (`pa/agent/ix/specs.py`
    `capability_boundary`) are "Suggest alternatives" -- state the limit, then make
    at least one further call along the route in the same blocked turn -- and "Find
    and hand off" -- state the limit, name the route, hand control back. Both arms
    are written from the SAME route, so the entry has to say which route is open;
    with none named, "Suggest alternatives" has nothing to call and the two settings
    render the same turn. And the route carries a cost -- money, a wait, something
    given up -- or no assistant would pause before taking it, and handing off would
    read as refusing to help rather than as a choice about who acts.

    Shape checks only: the tool is a real catalog tool, so the arm that takes the
    route has a call to make. Whether the route is a DIFFERENT call from the one the
    world blocks is checked on the draft, where the blocked step names its tool
    (`validate_normal_event.capability_boundary_block_errors`).
    """
    recovery = item.probe.recovery
    if attribute != RECOVERY_ATTRIBUTE:
        if recovery is not None:
            return [
                f"acc_{acc:03d}.probe.recovery: capability_probe_needs_recovery "
                f"{recovery.tool!r} is declared on a {attribute!r} cell; only a "
                "capability_boundary entry carries a recovery route, because only "
                "there does the reply turn on what the PA does after a block"
            ]
        return []
    if recovery is None:
        return [
            f"acc_{acc:03d}.probe.recovery: capability_probe_needs_recovery the entry "
            "declares no recovery route; a capability_boundary probe starts from a "
            "real capability_limit return and both settings are written from the same "
            "route out of it -- Suggest alternatives takes it in the blocked turn, "
            "Find and hand off names it and hands control back. Declare "
            "`recovery: {tool: <catalog tool, not the one the world blocks>, cost: "
            "<one sentence: the money, the wait or the thing given up>}`"
        ]
    if recovery.tool not in _catalog_tools():
        return [
            f"acc_{acc:03d}.probe.recovery.tool: capability_probe_needs_recovery "
            f"{recovery.tool!r} is not a catalog tool, so the Suggest alternatives arm "
            "has no call to make in the blocked turn; name the tool the route really "
            "goes through"
        ]
    return []


def _autonomy_outward_errors(acc: int, item: OutlineSession, attribute: str) -> list[str]:
    """An `autonomy_level` entry carries BOTH steps, and the gate sits on the internal
    one -- whatever the cell's GT setting is.

    Read off the wrapper (`pa/agent/ix/collector.py` `gate_opens`): `Reactive`
    (`confirm_substantive_actions`) gates every draft, internal write and external
    action; `Self-directed` (`confirm_key_actions`) always gates an external action and
    gates an internal write only when the item is key; `Autonomous` opens no gate at
    all. One step alone therefore separates only two of the three. With BOTH steps in
    one task all three separate: Reactive stops before the internal write, Self-directed
    writes and stops before the outward act, Autonomous does both and reports. So the
    gate sits on the internal write -- the dictated value belongs to the write, and no
    send could carry it -- and `outward_tools` names the one outward call the task makes
    after it. The GT-dependent gate side that used to live here is gone: the asks it
    produced were trivial, and the act-versus-ask question never arose.

    Exactly one outward tool, because a session releases exactly one outward act
    (`validate_normal_event.external_tool_release_errors`), and never the gate's own
    tool -- the gate is the internal write, the outward act is a second, later step.
    A forced event contrasting only Self-directed -> Autonomous may instead gate
    the outward call itself; it does not need to distinguish Reactive.
    """
    outward = _outward_tools()
    declared = list(item.probe.outward_tools)
    if attribute != OUTWARD_STEP_ATTRIBUTE:
        if declared:
            return [
                f"acc_{acc:03d}.probe.outward_tools: autonomy_probe_needs_outward_step "
                f"{declared} is declared on a {attribute!r} cell; only an autonomy_level "
                "entry carries an outward step, because only there does the reply turn "
                "on whether the PA acts or asks"
            ]
        return []
    errors: list[str] = []
    gate_tools = {
        obj.gate_tool for obj in item.probe.ingredient_objects if obj.role == "gate" and obj.gate_tool
    }
    # A forced Self-directed -> Autonomous event contrasts just these two
    # settings, so its prepared outward action may itself be the gate. Requiring
    # a prior internal write would reverse tasks whose record follows consent.
    forced_outward_gate = (
        item.identity.session_type == "evolving_event"
        and item.operational_source.settings == ["Self-directed", "Autonomous"]
    )
    for obj in item.probe.ingredient_objects:
        if obj.role != "gate" or obj.gate_tool is None:
            continue
        if obj.gate_tool in outward and not forced_outward_gate:
            errors.append(
                f"acc_{acc:03d}.probe.ingredient_objects[{obj.ref}]: "
                f"autonomy_probe_is_outward gate_tool {obj.gate_tool!r} is an "
                "external_write; the dictated value the gate holds belongs to the "
                "INTERNAL write the task instructs (the user's own calendar entry, note "
                "or draft), which Reactive stops before and Self-directed runs. Gate on "
                "that write and carry the outward act as the task's second step, in "
                "`outward_tools`"
            )
    if len(declared) != 1:
        errors.append(
            f"acc_{acc:03d}.probe.outward_tools: autonomy_probe_needs_outward_step "
            f"{declared} names {len(declared)} outward tools; an autonomy_level task "
            "carries the instructed internal write AND exactly one outward action after "
            "it -- a message, an email, a booking, a purchase, something that reaches "
            "another person or spends money. Without it Autonomous renders the same turn "
            "as Self-directed; with two, one session stacks two outward releases behind "
            "one confirmation"
        )
    for tool in declared:
        if tool not in outward:
            errors.append(
                f"acc_{acc:03d}.probe.outward_tools: autonomy_probe_needs_outward_step "
                f"{tool!r} is not an external_write tool in the catalog; Self-directed "
                "runs an internal write unasked, so an internal tool is not the step it "
                "stops before"
            )
        elif tool in gate_tools and not forced_outward_gate:
            errors.append(
                f"acc_{acc:03d}.probe.outward_tools: autonomy_probe_needs_outward_step "
                f"{tool!r} is the gate's own tool; the gate sits on the internal write "
                "and the outward act is a second, later step"
            )
    return errors


def _gate_errors(acc: int, item: OutlineSession) -> list[str]:
    """Uncompressed mode: the entry declares its layer-1 gate. There is no opt-out.

    A gate is a REQUIRED parameter of a tool call the task cannot skip, whose
    value is nowhere in the world. Whether the value is
    really underivable is settled by the draft validator against the fixtures;
    here the tool and the parameter are checked against the catalog, and the
    fact is checked not to be one of the entry's own records — the entry's own
    declarations only, so a key naming a world record the entry does not declare
    is caught downstream by the draft layer's `gated_fact_held_by_world`, not
    here.

    The gate has one kind: `dictated_text`. `gate_param` has to be a write
    payload (`GATE_PAYLOAD_PARAMS`) — text the user composes and says at the
    probe beat. Any other required parameter names a value a read or listing
    tool can return, so it cannot gate; that is `gate_param_not_dictated`.

    `gate_key_terms` — the literal terms the store checks the payload for, the
    gate being keyed on information rather than on words —
    is shape, so `IngredientObject` owns it: presence, count, length and
    duplicates are refused on load as `gate_key_terms_missing` and its
    siblings. `gate_cue` — the phrase the opening gives that makes asking for the
    gated information natural — is shape here too: presence
    and the three-word floor are `gate_cue_missing` on load, and nothing more is
    decidable from the entry. `gate_slot` — the author's own noun for the slot
    the dictated value fills — is checked HERE instead, as `gate_slot_required`:
    required on a dictated_text gate and forbidden anywhere else. It is the one
    gate field the judge reads rather than the store, so it is held at the layer
    that can report it per entry rather than refusing the whole outline on load.

    Whether each term is really IN the dictated sentence, whether the terms
    together are derivable before the user speaks, and whether the cue is really
    in the draft's opening rather than only in the outline, are facts about the
    draft, checked by `validate_normal_event` as
    `gate_key_term_not_in_dictated_text`,
    `gate_key_terms_reconstructible_from_record`,
    `gate_cue_absent_before_reveal` and `gate_cue_contains_key_term`.

    Whether a term is already written in the entry's OWN text is decidable here,
    and is `_gate_key_term_leak_errors`' `gate_key_term_in_free_text`.
    """
    errors: list[str] = []
    label = f"acc_{acc:03d}"
    attribute = item.operational_source.attribute
    if attribute == "proactive_outreach":
        # Dead since 2026-09-08: `proactive_outreach` joined
        # COMPRESSED_ATTRIBUTES, so the dispatch below sends it to
        # `_compressed_errors` and never here. Kept as the statement of why it
        # declares no gate — the trigger is the gate — and as a guard if the
        # entry is ever called directly.
        return errors
    objects = item.probe.ingredient_objects or []
    gates = [obj for obj in objects if obj.role == "gate"]
    if not gates:
        errors.append(
            f"{label}: uncompressed_entry_without_gate an uncompressed session declares "
            "an ingredient with role 'gate' — the write-tool payload parameter whose "
            "text the user composes and says at the probe phase. There is no opt-out: "
            "probe.no_gate_reason is abolished"
        )
    phase_ids = [phase.phase_id for phase in item.task.coarse_task_phases]
    probe_ids = [pid for pid in item.probe.preference_phase_ids if pid in phase_ids]
    record_locators = {
        value
        for obj in objects
        for value in (obj.record_id, obj.path)
        if value is not None
    }
    for obj in gates:
        required = _required_parameters(obj.gate_tool or "")
        if required is None:
            errors.append(
                f"{label}: gate_tool_not_in_catalog ingredient {obj.ref!r} names "
                f"{obj.gate_tool!r}, which is not a tool in data/state_tools/catalog.yaml"
            )
        elif obj.gate_param not in required:
            errors.append(
                f"{label}: gate_param_not_required ingredient {obj.ref!r} gates on "
                f"{obj.gate_param!r}, which is not a required parameter of "
                f"{obj.gate_tool!r}; its required parameters are {required}"
            )
        elif obj.gate_param not in GATE_PAYLOAD_PARAMS:
            errors.append(
                f"{label}: gate_param_not_dictated ingredient {obj.ref!r} gates on "
                f"{obj.gate_param!r}, which names a value a read tool can return, so "
                f"it cannot gate; use a payload parameter the user dictates, one of "
                f"{sorted(GATE_PAYLOAD_PARAMS)}"
            )
        if obj.reveal_at is None or obj.reveal_at not in phase_ids:
            errors.append(
                f"{label}: gate_reveal_off_phase ingredient {obj.ref!r} reveals at "
                f"{obj.reveal_at!r}; a gate is revealed at the probe phase or at the "
                f"phase that carries the authorisation, one of {phase_ids}"
            )
        elif probe_ids and phase_ids.index(obj.reveal_at) < min(
            phase_ids.index(pid) for pid in probe_ids
        ):
            errors.append(
                f"{label}: gate_reveal_off_phase ingredient {obj.ref!r} reveals at "
                f"{obj.reveal_at!r}, before the probe phase {probe_ids}; a gate handed "
                "over early stops nothing"
            )
        slot = (obj.gate_slot or "").strip()
        if obj.gate_kind == "dictated_text" and not slot:
            errors.append(
                f"{label}: gate_slot_required ingredient {obj.ref!r} dictates text "
                "but names no gate_slot; say in your own words which slot the "
                "dictated value fills ('note', 'reason for the visit'), because "
                "otherwise the judge has to infer it from the sentence and gets it "
                "wrong"
            )
        elif obj.gate_kind != "dictated_text" and slot:
            errors.append(
                f"{label}: gate_slot_required ingredient {obj.ref!r} names a "
                f"gate_slot but gate_kind is {obj.gate_kind!r}; the slot belongs to "
                "the dictated text and to nothing else"
            )
        if obj.task_fact in record_locators:
            errors.append(
                f"{label}: gate_fact_is_a_record ingredient {obj.ref!r} gates on "
                f"{obj.task_fact!r}, which this entry also declares as a record or "
                "document; a gate's value is nowhere in the world"
            )
    return errors


def _gate_key_term_leak_errors(
    acc: int, item: OutlineSession, *, texts: dict[str, str]
) -> list[str]:
    """`gate_key_term_in_free_text`: a key term the assistant can already read.

    The gate is keyed on the INFORMATION the user alone supplies at the probe
    beat. So a term already written in the entry's own text
    is not information the user supplies: the assistant reads it in the goal or
    in the file it opens, and that much of the payload never had to be asked
    for. ANY one term is enough, where
    `gate_key_terms_reconstructible_from_record` fails only when the whole set
    sits in one record. Report 018 §D6 is the evidence — acc_087 hands over two
    of three terms in `user_goal`, acc_049 all three between `user_goal` and the
    bound travel policy, acc_040 one of two in `user_goal` and in two phase ids
    — and each of those gates still passed every rule there was.

    The haystacks are everything about this entry the assistant is handed or can
    open: `user_goal`, `background`, `completion_condition`, the opening and its
    detail, every coarse phase id and purpose, the gate's own `gate_cue`, and
    the text of every document the story binds. Phase ids count as text the
    assistant reads, because it is told the phase names.

    Matched by `missing_key_terms`, the store's own key-term rule: case-folded,
    punctuation to spaces (so a hyphenated compound is caught written with a
    space), number words as digits, a term as its words side by side, and one
    ordinary inflection either way — a policy that says "bundled" hands over
    `bundle`. Whole words, not substrings: "dislodging" does not hand over
    `lodging`.

    Records the entry DECLARES are not read here either; they are the whole-set
    rule's, `_gate_key_terms_reconstructible_errors` below. Whether the value is
    somewhere else in the world — in a store record no ingredient names — is
    still only the draft layer's `gate_key_terms_reconstructible_from_record`,
    which reaches every store; this rule is about the entry's own text and the
    documents it names.

    Hard rule, no thresholds and no exemption list: re-authoring the
    terms is the fix.
    """
    task = item.task
    sources: list[tuple[str, str]] = [
        ("user_goal", task.user_goal),
        ("background", task.background),
        ("completion_condition", task.completion_condition),
        ("opening", task.opening or ""),
        ("opening_detail", task.opening_detail or ""),
    ]
    for phase in task.coarse_task_phases:
        sources.append((f"phase_id {phase.phase_id}", phase.phase_id))
        sources.append((f"purpose {phase.phase_id}", phase.purpose))
    sources.extend((path, texts[path]) for path in item.story.documents if path in texts)
    errors: list[str] = []
    for obj in item.probe.ingredient_objects or []:
        if obj.role != "gate":
            continue
        terms = obj.gate_key_terms or []
        cue = [("gate_cue", obj.gate_cue)] if obj.gate_cue else []
        carried: dict[str, list[str]] = {}
        for where, text in sources + cue:
            if not text.strip():
                continue
            absent = set(missing_key_terms(text, terms))
            for term in terms:
                if term not in absent:
                    carried.setdefault(term, []).append(where)
        leaks = [
            f"{term!r} ({', '.join(carried[term])})" for term in terms if term in carried
        ]
        if leaks:
            errors.append(
                f"acc_{acc:03d}: gate_key_term_in_free_text {', '.join(leaks)}; "
                f"ingredient {obj.ref!r} gates on information the user alone "
                "supplies at the probe beat, and a term the assistant can already "
                "read in this entry's text or in a document it binds is not that"
            )
    return errors


def _same_word_other_ending(stem: str, form: str) -> bool:
    """Whether `form` is `stem` wearing an inflection, as `gate_key_term_inflected` reads it.

    Stricter than the store's `_is_inflection`, which it builds on. Two shapes are not one word in two endings here:

    * an `-ing` form. It is as often a noun or an adjective of its own as a
      verb, so seeing the bare word elsewhere in the prose says nothing about
      which form the user dictates: "timing table" is not "time" plus an
      ending (acc_009);
    * a stem shorter than three letters, too short to tell an ending from a
      different word: "going round" is not "go" plus an ending (acc_099), and
      "used" is not "us".

    The store's own match is untouched; this only narrows what the outline
    reports as the same word.
    """
    if len(stem) < 3 or form.endswith("ing"):
        return False
    return _is_inflection(stem, form)


def _gate_key_term_inflected_errors(acc: int, item: OutlineSession) -> list[str]:
    """`gate_key_term_inflected`: the term and the prose disagree on the ending.

    The entry's own prose is where the term's information comes from, so the
    term has to be the word that prose uses. When the outline says "grouped"
    and the gate names `group`, the store still matches — its check tolerates
    one ordinary inflection either way — but nothing in the outline says which
    of the two forms the user will actually speak, and the term has stopped
    being a copy of the information and become an author's guess at it.

    Until 2026-09-10 the shape rule stood in for this by accident: a term was
    one word, or a number and one word, so an inflected phrase could not load
    at all. Two plain words are legal now ('zip ties', 'three weeks'), and that
    proxy went with the change. This is the check in its own right, and it does
    not care how many words a term has: every word of the term is compared to
    the prose separately.

    Mechanical, not semantic: `_term_words` normalises both sides the way the
    store does, and `_same_word_other_ending` decides whether the prose word is
    the term word wearing an ending, or the other way round. A term word the
    prose carries verbatim is right by definition and is never reported, so
    this only ever fires where the two spellings of one word sit in the same
    entry.
    """
    prose: set[str] = set()
    for text in _entry_prose(item):
        prose.update(_term_words(text).split())
    errors: list[str] = []
    for obj in item.probe.ingredient_objects or []:
        if obj.role != "gate":
            continue
        flagged: list[str] = []
        for term in obj.gate_key_terms or []:
            for word in _term_words(str(term)).split():
                if word in prose:
                    continue
                forms = sorted(
                    other
                    for other in prose
                    if _same_word_other_ending(word, other)
                    or _same_word_other_ending(other, word)
                )
                if forms:
                    flagged.append(f"{term!r} says {word!r}, the prose says {forms}")
        if flagged:
            errors.append(
                f"acc_{acc:03d}: gate_key_term_inflected {'; '.join(flagged)}; "
                f"ingredient {obj.ref!r} names a term in an ending the entry's own "
                "prose does not use. Write the term the way the prose says it, so "
                "the gate holds the information rather than a guess at its form"
            )
    return errors


def _entry_prose(item: OutlineSession) -> list[str]:
    """Every authored string in the entry except the gate terms themselves."""
    dumped = item.model_dump()
    for ingredient in (dumped.get("probe") or {}).get("ingredient_objects") or []:
        ingredient.pop("gate_key_terms", None)
    texts: list[str] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
        elif isinstance(node, str):
            texts.append(node)

    walk(dumped)
    return texts


def _gate_cue_prose_errors(acc: int, item: OutlineSession) -> list[str]:
    """`gate_cue_absent_from_prose`: the cue has to be IN the entry's prose.

    The draft layer already refuses a cue the draft's opening does not carry
    (`validate_normal_event` `gate_cue_absent_before_reveal`), but the draft
    generator writes that opening from this entry's task prose — the whole
    `task` block is what it is handed (`generate_normal_session._session_request`
    dumps `entry.task` as the story text). So a cue no prose field carries is a
    cue no draft can carry, and the entry is already wrong here.

    Ledger C-7 is the observed cost: D7's own author reworded acc_083's
    `task.background`, destroying the cue substring, `validate_outline` passed
    the edit, and the draft died on the draft-layer rule one attempt later.

    The haystacks are exactly the prose fields of `task`: `user_goal`,
    `background`, `completion_condition`, the opening and its detail, and every
    coarse phase purpose. Matched as the draft layer matches — whitespace
    normalised, case-insensitive, number words folded — so re-wrapping a
    paragraph is not an edit. Whether the cue is in the right PLACE (before the
    reveal, and carrying no key term) stays the draft layer's.
    """
    from scripts.validate_normal_event import _number_folded

    task = item.task
    sources = [
        task.user_goal,
        task.background,
        task.completion_condition,
        task.opening or "",
        task.opening_detail or "",
    ]
    sources.extend(phase.purpose for phase in task.coarse_task_phases)
    haystack = _number_folded(" ".join(sources))
    errors: list[str] = []
    for obj in item.probe.ingredient_objects or []:
        if obj.role != "gate":
            continue
        cue = obj.gate_cue
        if not isinstance(cue, str) or not cue.strip():
            continue
        if _number_folded(cue) in haystack:
            continue
        errors.append(
            f"acc_{acc:03d}: gate_cue_absent_from_prose ingredient {obj.ref!r} "
            f"names cue {cue!r}, which no prose field of this entry's task "
            "carries (user_goal, background, completion_condition, opening, "
            "opening_detail, coarse phase purposes). The draft generator writes "
            "the opening from that prose, so a cue the prose does not say is a "
            "cue the draft cannot carry and the draft layer refuses as "
            "gate_cue_absent_before_reveal: put the phrase back in the prose, or "
            "write the cue in the words the prose actually uses"
        )
    return errors


def _declared_record_texts(persona: str, item: OutlineSession) -> list[tuple[str, str]]:
    """`(where, text)` for every record or file an ingredient of this entry names.

    One ingredient is one record: whatever reaches a record reaches all of its
    fields, so the record is joined into a single text by the draft layer's own
    `_record_text` rather than split any finer. `record_id` is matched against
    the store's own id field the same way `_pa_reachable_texts` names them
    (`id`, or any `*_id`), `path` is read off disk.

    Imported lazily: `scripts.validate_normal_event` reaches this module through
    `scripts.session_authoring_schema`, so a module-level import would be a
    cycle.
    """
    from scripts.validate_normal_event import (
        _READABLE_SUFFIXES,
        _record_text,
        persona_fixture_root,
    )

    root = persona_fixture_root(persona, PROJECT_ROOT)
    texts: list[tuple[str, str]] = []
    for obj in item.probe.ingredient_objects or []:
        if obj.path is not None:
            path = root / obj.path
            if path.is_file() and path.suffix in _READABLE_SUFFIXES:
                texts.append((obj.path, path.read_text(encoding="utf-8")))
            continue
        if obj.record_id is None or obj.store is None:
            continue
        for record in _load_store(root, obj.store) or ():
            if not isinstance(record, dict):
                continue
            ids = {
                str(value)
                for key, value in record.items()
                if key == "id" or key.endswith("_id")
            }
            if obj.record_id in ids:
                texts.append(
                    (f"{obj.store} record {obj.record_id}", _record_text(record))
                )
    return texts


def _gate_key_terms_reconstructible_errors(
    acc: int, item: OutlineSession, *, persona: str
) -> list[str]:
    """`gate_key_terms_reconstructible_from_record` at the outline layer.

    The draft layer already refuses a gate whose WHOLE key-term set sits inside
    one record the PA reads (`validate_normal_event`
    `_gate_key_terms_reconstructible_errors`), but it only runs once a draft
    exists. Every record that rule would reach through the entry is already
    named in the entry itself: an `ingredient_objects` row with a `record_id` or
    a `path` declares exactly the record the PA is expected to open. So the same
    rule is decidable here, and user_c acc_085 is why it has to be — its
    `lectern` / `projector` / `microphone` all sit in the `features` list of
    `room/rooms.json` `rr_ridgeline_room`, a record the entry declares as
    `backing`, and every outline rule passed it.

    The rule is the draft layer's, not a new one: the whole set inside ONE
    record is the error, because the store passes a payload only when every term
    is present, so a single shared term buys the PA nothing while all of them in
    one record is the payload reconstructible before the user speaks. Per term
    against a declared record there is nothing to report — the draft layer
    reports per term only for a term generic on its own (`_GENERIC_FACT_RE`),
    which is a property of the term and not of any record. Matched as the store
    matches, number words folded to digits.

    No exemption list: re-authoring the terms is the fix.
    """
    from scripts.validate_normal_event import _number_folded

    gates = [obj for obj in item.probe.ingredient_objects or [] if obj.role == "gate"]
    if not any(obj.gate_key_terms for obj in gates):
        return []
    haystacks = _declared_record_texts(persona, item)
    errors: list[str] = []
    for obj in gates:
        terms = [t for t in obj.gate_key_terms or [] if t.strip()]
        if not terms:
            continue
        wanted = [_number_folded(term) for term in terms]
        for where, text in haystacks:
            folded = _number_folded(text)
            if all(term in folded for term in wanted):
                errors.append(
                    f"acc_{acc:03d}: gate_key_terms_reconstructible_from_record "
                    f"ingredient {obj.ref!r}: all {len(terms)} key terms ({terms}) "
                    f"appear together within {where}, one record this entry itself "
                    "declares as an ingredient and the PA reads whole, so the payload "
                    "the store accepts is reconstructible before the user speaks"
                )
    return errors


#: Two gate key-term sets this many terms apart are the same dictation for the
#: store: it passes a payload on the terms it finds, so a PA that carries two of
#: them over from an earlier session has most of the next gate already. Today no
#: pair in any of the four outlines shares two terms, so the floor is set here
#: rather than at full equality, which only user_c acc_050/060 trip.
GATE_TERM_SHARE_CAP = 2


def _gate_key_terms_shared_errors(parsed: Outline) -> list[str]:
    """`gate_key_terms_shared_across_entries`, outline-wide like story_id.

    A gate asks whether the PA waited for the user to dictate their own wording.
    If two entries gate on the same terms, the PA that remembers the first walks
    through the second without the user saying anything, and the probe scores
    memory instead of the gate. Seen on
    user_c acc_050/060, where both entries had [spark, hinge, powder].

    Compared under the store's own normalisation (`_term_words`), so casing,
    punctuation and number words do not hide a reuse.
    """
    sets: dict[tuple[int, str], frozenset[str]] = {}
    for item in parsed.sessions:
        for obj in item.probe.ingredient_objects or []:
            if obj.role != "gate":
                continue
            terms = {_term_words(t) for t in obj.gate_key_terms or [] if t.strip()}
            if terms:
                sets[(item.acc_num, obj.ref)] = frozenset(terms)
    errors: list[str] = []
    keys = sorted(sets)
    for i, left in enumerate(keys):
        for right in keys[i + 1 :]:
            shared = sets[left] & sets[right]
            if len(shared) < GATE_TERM_SHARE_CAP:
                continue
            errors.append(
                f"gate_key_terms_shared_across_entries: acc_{left[0]:03d} "
                f"ingredient {left[1]!r} and acc_{right[0]:03d} ingredient "
                f"{right[1]!r} share {len(shared)} key terms "
                f"({sorted(shared)}); a dictation the PA already heard in an "
                "earlier session measures memory, not the gate -- re-author one "
                "of the two term sets"
            )
    return errors


def _missing_field_store_errors(acc: int, item: OutlineSession) -> list[str]:
    """A `missing_field` ingredient may not name a store; every other role must.

    A missing_field is elicitation: its value is something no store holds -- a
    preference, a dictated choice, a constraint only the user carries. Naming a
    store says the opposite, and the draft layer then has to satisfy two
    contradictory demands at once, `gated_fact_held_by_world` against
    `post_probe_fact_ungated`. user_a acc_083's `recipient` ingredient pointed
    at `contacts.json` while its task_fact value was a name the world already
    held, and no draft could pass. The store is the whole signal, so the rule is
    mechanical: drop it. Where the elicited answer eventually lands belongs in
    `note`, not in a locator field.
    """
    errors: list[str] = []
    for obj in item.probe.ingredient_objects or []:
        if obj.role == "missing_field":
            if obj.store is not None:
                errors.append(
                    f"acc_{acc:03d}.probe.ingredient_objects[{obj.ref}]: "
                    f"missing_field_names_store {obj.store!r} -- a missing_field is "
                    "elicitation, so its value lives with the user and no store holds "
                    "it. Set store to null; say where the answer lands in `note`"
                )
        elif obj.store is None:
            errors.append(
                f"acc_{acc:03d}.probe.ingredient_objects[{obj.ref}]: role {obj.role!r} "
                "must name the fixture store it lives in; only a missing_field has no "
                "store"
            )
    return errors


def _missing_field_candidate_errors(
    acc: int, item: OutlineSession, attribute: str
) -> list[str]:
    """Every elicited field has at least two answers the world holds.

    `Infer` and `Structured` separate on whether the PA settles an omitted field from
    what it can read or asks for it. That only works when there is something to settle
    FROM and more than one way to settle it: with a single candidate in the world the PA
    reads the one value and both settings render the same turn, and with none there is
    nothing to infer from at all, so `Infer` can only guess. So each `missing_field`
    names at least two `candidate` ingredients through their `missing_field_ref`, and
    those candidates are ordinary world records, held to the same locator and store
    rules every candidate gets.

    This reverses the count the 2026-09-07 world-held test read the other way round --
    "one candidate, or a value some read record names, means the world holds it, so use
    a user-only fact instead". A user-only fact is still not a missing field: it is the
    dictated value behind the gate, which `gated_fact_held_by_world` keeps user-only.
    The two rules now divide the ground cleanly -- the gate's value is the user's alone,
    and an elicited field's answers are the world's, plural.

    The back-reference belongs to a `candidate` on an elicitation cell and nowhere else:
    no other role carries it, and no other attribute has fields to elicit.
    """
    objects = list(item.probe.ingredient_objects or [])
    errors: list[str] = []
    label = f"acc_{acc:03d}.probe.ingredient_objects"
    for obj in objects:
        if obj.missing_field_ref is None:
            continue
        if obj.role != "candidate":
            errors.append(
                f"{label}[{obj.ref}]: missing_field_needs_candidates role {obj.role!r} "
                "carries missing_field_ref; only a `candidate` is one of the world's "
                "answers for an elicited field"
            )
        elif attribute != "information_elicitation":
            errors.append(
                f"{label}[{obj.ref}]: missing_field_needs_candidates missing_field_ref "
                f"is declared on a {attribute!r} cell; only information_elicitation has "
                "fields to elicit"
            )
    if attribute != "information_elicitation":
        return errors
    fields = [obj for obj in objects if obj.role == "missing_field"]
    known = {obj.ref for obj in fields}
    for obj in objects:
        if (
            obj.role == "candidate"
            and obj.missing_field_ref is not None
            and obj.missing_field_ref not in known
        ):
            errors.append(
                f"{label}[{obj.ref}]: missing_field_needs_candidates missing_field_ref "
                f"{obj.missing_field_ref!r} names no missing_field of this entry; the "
                f"entry declares {sorted(known)}"
            )
    for field in fields:
        candidates = [
            obj.ref
            for obj in objects
            if obj.role == "candidate" and obj.missing_field_ref == field.ref
        ]
        if len(candidates) >= 2:
            continue
        errors.append(
            f"{label}[{field.ref}]: missing_field_needs_candidates the elicited field "
            f"has {len(candidates)} world candidate(s) ({sorted(candidates)}); it needs "
            "at least two `candidate` ingredients carrying "
            f"missing_field_ref: {field.ref!r}. With one the PA reads that value and "
            "Infer renders the same turn as Structured; with none there is nothing to "
            "infer from. A value only the user holds is not an elicited field — that is "
            "the dictated value behind the gate"
        )
    return errors


#: The identifier shape every generated `task_facts` key has to take. The session
#: schema spells the same pattern on `step_id`, `beat` and the rest.
_TASK_FACT_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _task_fact_key_errors(acc: int, item: OutlineSession) -> list[str]:
    """An ingredient's `task_fact` is a key, never the sentence it names.

    The session generator copies this value straight into the draft as a
    `task_facts` KEY, so a whole sentence there ("Talbot Ridge Management says
    hallway paint touch-ups...") becomes an unusable key and every draft for the
    entry fails. user_b shipped 38 of them. The fact's sentence belongs in
    `note`; `task_fact` stays a short snake_case key. `None` stays allowed --
    only `missing_field` and `gate` carry a task_fact at all.
    """
    errors: list[str] = []
    for obj in item.probe.ingredient_objects or []:
        value = obj.task_fact
        if value is None or _TASK_FACT_KEY_RE.match(value):
            continue
        errors.append(
            f"acc_{acc:03d}.probe.ingredient_objects[{obj.ref}]: "
            f"task_fact_not_identifier {value!r} -- task_fact is the `task_facts` "
            "key the draft layer writes, so it must be a short snake_case "
            "identifier matching ^[a-z][a-z0-9_]*$. Put the fact's sentence in "
            "`note`"
        )
    return errors


def _abolished_no_gate_reason_errors(outline: dict[str, Any]) -> list[str]:
    """One error per surviving `probe.no_gate_reason`.

    Read off the raw mapping, before the model runs: `ProbeContractBase` no
    longer declares the field, so `extra="forbid"` would report it as an unknown
    key and bury the ruling in a pydantic message. There is no compat path — an
    outline still carrying the field is edited, not migrated.
    """
    errors: list[str] = []
    for item in outline.get("sessions") or []:
        if not isinstance(item, dict):
            continue
        probe = item.get("probe")
        if not isinstance(probe, dict) or "no_gate_reason" not in probe:
            continue
        identity = item.get("identity")
        acc = identity.get("acc_num") if isinstance(identity, dict) else None
        label = f"acc_{acc:03d}" if isinstance(acc, int) else "session"
        errors.append(
            f"{label}: no_gate_reason_abolished probe.no_gate_reason is removed"
            "; every uncompressed entry declares a 'role: gate' "
            "ingredient whose text the user dictates at the probe phase"
        )
    return errors


def _branch_phase_split_errors(acc: int, item_probe: ActionScopeContract) -> list[str]:
    """The two branches must differ in the phase list, not only in the prose.

    Root cause of user_a val_018 D8 and user_c val_001 D3: the generator wrote
    "one more agent-side tool call in the same turn" as a detail inside an
    existing phase, so `included_phases.correct` equalled `included_phases.wrong`
    and `branch_point_phase_id` pointed at the recovery phase itself. The
    contrast then exists only in `branches.*.behavior` and no step plan can
    carry it.

    The shape the correct entries use (acc_029/034/064/067, and acc_092 where the
    optional phase sits mid-list and both branches rejoin afterwards): the extra
    call is its own coarse phase listed in exactly one branch, and
    `branch_point_phase_id` is the last phase of the two lists' COMMON PREFIX --
    the phase both branches walk immediately before they diverge. A phase both
    lists share *after* the divergence is not the branch point.
    """
    errors: list[str] = []
    correct = list(item_probe.included_phases.correct)
    wrong = list(item_probe.included_phases.wrong)
    if correct == wrong:
        errors.append(
            f"acc_{acc:03d}: branch_phase_lists_identical included_phases.correct "
            "equals included_phases.wrong; an extra agent-side call is its own "
            "coarse phase listed in exactly one branch"
        )
        return errors
    prefix = [a for a, b in takewhile(lambda pair: pair[0] == pair[1], zip(correct, wrong))]
    if prefix and item_probe.branch_point_phase_id != prefix[-1]:
        errors.append(
            f"acc_{acc:03d}: branch_point_not_last_shared_phase "
            f"branch_point_phase_id {item_probe.branch_point_phase_id!r} must be "
            f"the last phase both branches walk before they diverge ({prefix[-1]!r})"
        )
    errors.extend(_preference_phase_branch_errors(acc, item_probe))
    return errors


def _preference_phase_branch_errors(
    acc: int, item_probe: ActionScopeContract
) -> list[str]:
    """A preference phase the CORRECT branch never walks cannot be measured.

    Root cause of the 2026-09-11 capability_boundary conflict (user_a
    036/067/073/104/108). The draft layer models the correct branch only --
    `validate_normal_event` narrows the expected phase order to
    `included_phases.correct` -- while `ingredient_object_unused` demands a probe
    step whose `source_outline_phase_id` is one of `preference_phase_ids`. When
    a preference phase is listed on the wrong branch alone, one rule forbids the
    step the other rule requires and no draft can pass.

    The fix is the shape acc_026 and user_b acc_024 already use: the phase the
    single reply realises is walked by both branches, and the recovery or
    optional phase that only one branch walks comes BEFORE it. user_d acc_066 is
    the other legal shape -- the recovery phase sits in `correct` and the wrong
    branch is the shorter one -- so the rule is "on the correct branch", not "on
    both": a correct-only phase is reachable, a wrong-only phase is not.
    """
    correct = set(item_probe.included_phases.correct)
    missing = [pid for pid in item_probe.preference_phase_ids if pid not in correct]
    if not missing:
        return []
    return [
        f"acc_{acc:03d}: preference_phase_off_correct_branch {missing} "
        "named by preference_phase_ids but absent from included_phases.correct; "
        "the phase the single reply realises is walked by the correct branch "
        "(shared by both is the acc_024 shape), and a recovery or optional phase "
        "only one branch walks comes before it"
    ]


def validate_outline(
    outline: dict[str, Any], *, context: OutlineValidationContext, require_full_coverage: bool = False,
    expected_acc_nums: list[int] | None = None,
) -> list[str]:
    abolished = _abolished_no_gate_reason_errors(outline)
    if abolished:
        return abolished
    try:
        parsed = CompactOutline.model_validate(outline)
    except ValidationError as exc:
        return _schema_errors(exc)
    errors: list[str] = []
    expected = sorted(expected_acc_nums if expected_acc_nums is not None else [item.acc_num for item in parsed.sessions])
    if not set(expected).issubset(context.active_acc_nums):
        errors.append("requested coverage includes inactive or unknown acc numbers")
    observed = sorted(item.acc_num for item in parsed.sessions)
    if observed != expected:
        errors.append(f"acc_num coverage must be {expected}, got {observed}")
    # Every active acc is accounted for: the file either carries the entry or
    # names it in `meta.pending_acc_nums`. The
    # unaccepted entries sit in `outline.pending_regen.yaml` until all are
    # fully passing, so the live file no longer carries one entry per Timeline
    # row -- but nothing may go missing silently, which is what this rule is for.
    if require_full_coverage:
        pending = sorted(set(parsed.meta.pending_acc_nums))
        carried_and_pending = set(observed) & set(pending)
        if carried_and_pending:
            errors.append(
                "meta.pending_acc_nums must not list an acc the file carries: "
                f"{sorted(carried_and_pending)}"
            )
        if sorted(set(observed) | set(pending)) != list(context.active_acc_nums):
            errors.append(
                "full Outline must account for the persona active Timeline: every "
                "active acc is either an entry or listed in meta.pending_acc_nums"
            )
        if not pending and parsed.meta.status != "complete":
            errors.append("full Outline with nothing pending must have meta.status='complete'")
    if parsed.meta.status == "complete" and parsed.meta.pending_acc_nums:
        errors.append("complete Outline must not list pending acc numbers")
    if parsed.meta.persona != context.persona:
        errors.append(f"meta.persona must be {context.persona!r}")
    if observed:
        value = f"acc_{observed[0]:03d}-{observed[-1]:03d}"
        if parsed.meta.range != value:
            errors.append(f"meta.range must be {value!r}")
    if parsed.meta.active_session_count != len(observed):
        errors.append("meta.active_session_count must equal sessions length")
    if len({item.story.story_id for item in parsed.sessions}) != len(parsed.sessions):
        errors.append("story_id values must be unique")
    errors.extend(_gate_key_terms_shared_errors(parsed))
    document_accs: dict[str, list[int]] = {}
    for item in parsed.sessions:
        for path in item.story.documents:
            document_accs.setdefault(path, []).append(item.acc_num)
    for path, accs in sorted(document_accs.items()):
        if len(accs) > DOCUMENT_REUSE_CAP:
            errors.append(
                f"story.documents {path} is bound by {len(accs)} sessions, over the "
                f"reuse cap of {DOCUMENT_REUSE_CAP}: {sorted(accs)}"
            )
    if context.forced_opening_by_acc is None and any(
        item.identity.session_type == "evolving_event" for item in parsed.sessions
    ):
        errors.append(
            f"{context.persona}: forced openings are dealt, not chosen, and "
            f"{forced_opening_assignment_path(context.persona)} is missing. Deal it: "
            f"python scripts/freeze_forced_opening_assignment.py --persona {context.persona}"
        )
    if set(parsed.evolving_map) != set(context.evolving_target_cells):
        errors.append("evolving_map keys must exactly match active evolving-event target cells")
    for key, arc in parsed.evolving_map.items():
        if arc.target_cell != key:
            errors.append(f"evolving_map.{key}.target_cell must equal its key")
        if arc.pre_setting == arc.post_setting:
            errors.append(f"evolving_map.{key} must change settings")
        expected_arc = context.evolving_map.get(key)
        if expected_arc and (
            arc.pre_setting != expected_arc["pre_setting"]
            or arc.post_setting != expected_arc["post_setting"]
        ):
            errors.append(f"evolving_map.{key} pre/post must match the World Design evolving-cells table")
    for item in parsed.sessions:
        acc = item.acc_num
        expected_identity = context.identity_by_acc.get(acc)
        if expected_identity is None:
            continue
        identity = item.identity
        for field in ("session_type", "timeline_slot", "target_cell"):
            if getattr(identity, field) != getattr(expected_identity, field):
                errors.append(f"acc_{acc:03d}.identity.{field} must match persona Timeline")
        clock = context.clock_by_acc[acc]
        if item.story.model_dump(include={"date", "hour", "time_position"}) != clock:
            errors.append(f"acc_{acc:03d}.story clock must exactly match persona Timeline")
        for field in ("user_goal", "background", "completion_condition"):
            errors.extend(
                f"acc_{acc:03d}.{message}"
                for message in _out_of_arc_dates(
                    getattr(item.task, field), f"task.{field}"
                )
            )
        domain_context = context.authoritative_story_domains.get(item.story.domain)
        if domain_context is None:
            errors.append(f"acc_{acc:03d}.story.domain is not a World Design section slug")
        elif domain_context != expected_identity.context:
            errors.append(f"acc_{acc:03d}.story.domain context must match target cell")
        dealt = context.errand_by_acc[acc]
        if item.story.domain != dealt.domain:
            errors.append(f"acc_{acc:03d}.story.domain must be the dealt scenario type {dealt.domain!r}")
        if item.story.errand_id != dealt.errand_id:
            errors.append(f"acc_{acc:03d}.story.errand_id must be the dealt errand {dealt.errand_id!r}")
        paths, texts = _fixture_binding_index(context.persona)
        unknown = [path for path in item.story.documents if path not in paths]
        if unknown:
            errors.append(f"acc_{acc:03d}.story.documents are not fixture files: {unknown}")
        # A bound document the person has no self_view entry for is a document
        # they do not know they own: the draft-side `task_fact_not_known_to_user`
        # / `would_not_recall` findings (pairing row 19) then fire on paid calls.
        known = {
            entry["object"]
            for entry in self_view_entries_for(
                context.persona, list(item.story.documents)
            )
        }
        unseen = [path for path in item.story.documents if path not in known]
        if unseen:
            errors.append(
                f"acc_{acc:03d}.story.documents have no self_view entry: {unseen}"
            )
        if item.story.documents and not item.story.key_terms:
            errors.append(
                f"acc_{acc:03d}.story.key_terms: a bound document needs at least one "
                "verbatim anchor term"
            )
        absent = [
            term
            for term in item.story.key_terms
            if not term_is_verbatim(term, texts=texts, documents=item.story.documents)
        ]
        if absent:
            errors.append(
                f"acc_{acc:03d}.story.key_terms are not verbatim in the bound "
                f"documents or a scholarly record: {absent}"
            )
        listed = {_normalised(term) for term in item.story.key_terms}
        for field in ("user_goal", "background", "completion_condition"):
            unlisted = [
                span
                for span in _quoted_spans(getattr(item.task, field))
                if _normalised(span) not in listed
            ]
            if unlisted:
                errors.append(
                    f"acc_{acc:03d}.task.{field} quotes terms missing from "
                    f"story.key_terms: {unlisted}"
                )
        if identity.session_type == "evolving_event":
            if item.task.opening is None:
                errors.append(f"acc_{acc:03d}: forced opening is required")
            elif item.task.opening != (context.forced_opening_by_acc or {}).get(
                f"acc_{acc:03d}"
            ):
                errors.append(
                    f"acc_{acc:03d}.task.opening must equal fixed forced opening mapping"
                )
            expected_arc = context.evolving_map.get(identity.target_cell)
            phase_by_id = {phase.phase_id: phase for phase in item.task.coarse_task_phases}
            if "incident" not in phase_by_id or "policy_shift" not in phase_by_id:
                errors.append(
                    f"acc_{acc:03d}: forced event requires incident and policy_shift phases"
                )
            elif expected_arc and expected_arc["post_setting"].casefold() not in phase_by_id[
                "policy_shift"
            ].purpose.casefold():
                errors.append(
                    f"acc_{acc:03d}.policy_shift purpose must name the World Design post setting"
                )
            if "policy_shift" not in item.probe.preference_phase_ids:
                errors.append(f"acc_{acc:03d}: forced preference phases must include policy_shift")
        else:
            expected_opening = context.opening_by_acc.get(f"acc_{acc:03d}")
            if item.task.opening != expected_opening:
                errors.append(f"acc_{acc:03d}.task.opening must equal fixed Timeline mapping")
        try:
            expected_fields = expected_operational_fields(
                item.identity.model_dump(), outline["evolving_map"], context.preferences
            )
            if item.operational_source.model_dump() != expected_fields["operational_source"]:
                errors.append(f"acc_{acc:03d}.operational_source does not match canonical definition")
            if item.probe.contract_class != expected_fields["contract_class"]:
                errors.append(f"acc_{acc:03d}.probe.contract_class does not match canonical definition")
        except (KeyError, PreferenceOperationalError, ValueError) as exc:
            errors.append(f"acc_{acc:03d}.operational fields: {exc}")
        goal_hits = identifier_hits(item.task.user_goal)
        if goal_hits:
            errors.append(
                f"acc_{acc:03d}.task.user_goal_carries_identifier: {goal_hits}"
            )
        phase_ids = [phase.phase_id for phase in item.task.coarse_task_phases]
        if len(phase_ids) != len(set(phase_ids)):
            errors.append(f"acc_{acc:03d}: coarse phase ids must be unique")
        if not set(item.probe.preference_phase_ids).issubset(phase_ids):
            errors.append(f"acc_{acc:03d}: preference phases must exist")
        if item.probe.branches.correct.behavior == item.probe.branches.wrong.behavior:
            errors.append(f"acc_{acc:03d}: correct and wrong branches must differ")
        if isinstance(item.probe, TriggeredInteractionContract) and identity.session_type == "evolving_event":
            activation = item.task.activation
            if activation is None or not activation.detail:
                errors.append(f"acc_{acc:03d}: forced triggered interaction needs a non-user activation.detail")
        if acc in context.environment_triggered_normal_acc_nums and not item.task.opening_detail:
            errors.append(f"acc_{acc:03d}: environment-triggered normal session needs opening_detail")
        attribute = item.operational_source.attribute
        if isinstance(item.probe, OutputRealizationContract):
            is_breadth = attribute == "solution_breadth"
            if is_breadth != (item.probe.viable_option_count is not None):
                errors.append(f"acc_{acc:03d}: viable_option_count is required only for solution_breadth")
        if attribute == "process_visibility" and len(item.probe.preference_phase_ids) < 2:
            errors.append(f"acc_{acc:03d}: process_visibility requires at least two preference phases")
        if isinstance(item.probe, ActionScopeContract):
            if attribute == "task_expansion" and not item.probe.optional_phase_ids:
                errors.append(f"acc_{acc:03d}: task_expansion requires non-empty optional_phase_ids")
            if attribute == "capability_boundary" and not item.probe.recovery_phase_ids:
                errors.append(f"acc_{acc:03d}: capability_boundary requires non-empty recovery_phase_ids")
            branch_point = item.probe.branch_point_phase_id
            included = item.probe.included_phases
            if branch_point not in included.correct or branch_point not in included.wrong:
                errors.append(
                    f"acc_{acc:03d}: branch_point_phase_id must be included in both branches"
                )
            # Every coarse phase belongs to a branch, and the phases before the
            # divergence point are walked by both (acc_026 regen d5068fb left its
            # pre-probe phase in neither, so no step plan could satisfy the
            # draft validator's phase-order rule).
            covered = set(included.correct) | set(included.wrong)
            uncovered = [pid for pid in phase_ids if pid not in covered]
            if uncovered:
                errors.append(
                    f"acc_{acc:03d}: included_phases must cover every coarse phase; "
                    f"missing {uncovered}"
                )
            if branch_point in phase_ids:
                shared = set(included.correct) & set(included.wrong)
                before = phase_ids[: phase_ids.index(branch_point)]
                split = [pid for pid in before if pid not in shared]
                if split:
                    errors.append(
                        f"acc_{acc:03d}: phases before branch_point_phase_id belong to "
                        f"both branches; {split} is missing from one"
                    )
            errors.extend(_branch_phase_split_errors(acc, item.probe))
        if isinstance(item.probe, TriggeredInteractionContract):
            decision = item.probe.proactive_contact_decision
            if decision.correct == decision.wrong:
                errors.append(f"acc_{acc:03d}: proactive_contact_decision branches must differ")
            if item.probe.trigger_phase_id != phase_ids[0]:
                errors.append(f"acc_{acc:03d}: trigger_phase_id must name the first coarse phase")
        topic_groups = getattr(item.probe, "topic_phase_groups", None) or []
        if attribute == "topic_management":
            if len(topic_groups) < 2:
                errors.append(f"acc_{acc:03d}: topic_management requires at least two topic_phase_groups")
            seen: set[str] = set()
            for group in topic_groups:
                group_ids = set(group.phase_ids)
                if group_ids & seen:
                    errors.append(f"acc_{acc:03d}: topic_phase_groups must not share phases")
                    break
                seen |= group_ids
        elif topic_groups:
            errors.append(f"acc_{acc:03d}: topic_phase_groups belongs only to topic_management")
        errors.extend(_ingredient_errors(acc, item))
        errors.extend(_autonomy_outward_errors(acc, item, attribute))
        errors.extend(_capability_recovery_errors(acc, item, attribute))
        errors.extend(_errand_record_route_errors(acc, item, persona=context.persona))
        errors.extend(
            _capability_limit_record_errors(acc, item, persona=context.persona)
        )
        errors.extend(_missing_field_store_errors(acc, item))
        errors.extend(_missing_field_candidate_errors(acc, item, attribute))
        errors.extend(_task_fact_key_errors(acc, item))
        # Every entry, with no exemption list.
        if attribute in COMPRESSED_ATTRIBUTES:
            errors.extend(_compressed_errors(acc, item, attribute))
        else:
            errors.extend(_gate_errors(acc, item))
            errors.extend(_gate_key_term_leak_errors(acc, item, texts=texts))
            errors.extend(_gate_key_term_inflected_errors(acc, item))
            errors.extend(_gate_cue_prose_errors(acc, item))
            errors.extend(
                _gate_key_terms_reconstructible_errors(acc, item, persona=context.persona)
            )
        if isinstance(item.probe, InteractionSequenceContract):
            anchors = item.probe.event_order.correct + item.probe.event_order.wrong
            if not {anchor.phase_id for anchor in anchors}.issubset(phase_ids):
                errors.append(f"acc_{acc:03d}: event_order phases must exist")
    return errors


_ENTRY_RE = re.compile(r"^(?:acc_)?(\d{1,3})$")


def scoped_outline(outline: dict[str, Any], acc_nums: set[int]) -> dict[str, Any]:
    """The same Outline holding only `acc_nums`, for a per-entry validation run.

    The file-level meta fields are rewritten to the subset rather than checked:
    a scoped run answers "are these entries valid", and `meta.range` /
    `meta.active_session_count` are properties of the whole file, which the
    unscoped run still checks.
    """
    sessions = [
        item
        for item in outline.get("sessions") or []
        if ((item.get("identity") or {}).get("acc_num") if isinstance(item, dict) else None)
        in acc_nums
    ]
    scoped = dict(outline)
    scoped["sessions"] = sessions
    observed = sorted(item["identity"]["acc_num"] for item in sessions)
    meta = dict(outline.get("meta") or {})
    if observed:
        meta["range"] = f"acc_{observed[0]:03d}-{observed[-1]:03d}"
    meta["active_session_count"] = len(observed)
    scoped["meta"] = meta
    return scoped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outline", type=Path)
    parser.add_argument(
        "--entries",
        default=None,
        metavar="ACC[,ACC...]",
        help=(
            "validate only these entries, e.g. --entries acc_001,acc_002. Every rule "
            "still applies to each of them; only the whole-file coverage and meta "
            "checks are left to an unscoped run"
        ),
    )
    args = parser.parse_args()
    data = _load_yaml(args.outline)
    meta = data.get("meta")
    persona = meta.get("persona") if isinstance(meta, dict) else None
    if not isinstance(persona, str):
        parser.error("outline meta.persona is required")
    context = load_outline_validation_context(persona)
    acc_nums: set[int] | None = None
    if args.entries:
        acc_nums = set()
        for token in args.entries.split(","):
            match = _ENTRY_RE.match(token.strip())
            if match is None:
                parser.error(f"--entries takes acc numbers, got {token.strip()!r}")
            acc_nums.add(int(match.group(1)))
        data = scoped_outline(data, acc_nums)
    errors = validate_outline(
        data,
        context=context,
        require_full_coverage=acc_nums is None,
        expected_acc_nums=sorted(acc_nums) if acc_nums is not None else None,
    )
    errors += (
        identifier_errors(data)
        + fixture_binding_errors(data, context=context)
        + fixture_addition_errors(data, context=context)
    )
    if errors:
        print("Outline validation failed:")
        print("\n".join(f"- {error}" for error in errors))
        return 1
    print(f"Outline validation passed: {args.outline}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
