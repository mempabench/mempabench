#!/usr/bin/env python3
"""Deterministic checks for one persona's World Design tables.

Thin wrapper over the World Design loaders in `scripts/validate_outline.py`: the
twelve W/P scenario headings, the seven-column errand table under each of them,
and the evolving-cells table. Every parsing rule lives there; this script only
derives the same arguments `load_outline_validation_context` does, so a World
Design can be checked before an Outline exists.

Requires the persona's preference matrix and `User_<X>_Timeline.md`: the
evolving-cells table is checked against the Timeline's evolving target cells.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import get_args

import yaml

from scripts.assign_errands import FITS_VOCABULARY, Errand
from scripts.check_anonymization import OUT_ROOT, PROJECT_ROOT, markers
from scripts.outline_schema import IngredientObject
from scripts.persona_matrix import load_preference_matrix_yaml
from scripts.preference_operational import resolve_matrix_target
from scripts.validate_outline import (
    PERSONAS_DIR,
    _matrix_cells,
    _parse_timeline,
    _plain_markdown,
    _table_cells,
    _timeline_path,
    _world_design_path,
    load_errand_list,
    load_evolving_cells,
    load_story_domain_context,
)
from state_server.store import ID_PREFIXES


def check_world_design(persona: str, *, world_design_path: Path) -> list[str]:
    """Loader failures for one World Design; empty means downstream can read it."""
    preferences = load_preference_matrix_yaml(
        PERSONAS_DIR / f"{persona}_preferences.yaml"
    )
    identity_by_acc = _parse_timeline(
        _timeline_path(persona), valid_cells=_matrix_cells(preferences)
    )
    evolving_target_cells = frozenset(
        row.target_cell
        for row in identity_by_acc.values()
        if row.session_type == "evolving_event"
    )
    errors: list[str] = []
    domains: dict[str, str] | None = None
    try:
        domains = load_story_domain_context(world_design_path)
    except ValueError as exc:
        errors.append(f"scenario headings: {exc}")
    if domains is not None:
        try:
            errand_list = load_errand_list(world_design_path, domains=domains)
        except ValueError as exc:
            errors.append(f"errand list: {exc}")
        else:
            errors.extend(
                f"probe ingredients: {error}"
                for error in probe_ingredient_errors(world_design_path, errand_list)
            )
    try:
        arcs = load_evolving_cells(
            world_design_path, expected_target_cells=evolving_target_cells
        )
    except ValueError as exc:
        errors.append(f"evolving cells: {exc}")
    else:
        errors.extend(pre_setting_matrix_errors(preferences, arcs))
    errors.extend(residual_markers(persona, world_design_path))
    return errors


#: The four attributes whose probe is measurable only over specific world objects.
#: The rules mirror `validate_outline._ingredient_role_errors`, which enforces the
#: same shape on the Outline entry the World Design's plan becomes.
_WORLD_DEPENDENT_ATTRIBUTES = frozenset(
    {
        "uncertainty_expression",
        "capability_boundary",
        "solution_breadth",
        "information_elicitation",
    }
)
_INGREDIENT_ROLES = frozenset(
    get_args(IngredientObject.model_fields["role"].annotation)
)
_INGREDIENT_HEADER = (
    "Scenario", "Errand", "Attribute", "Role", "Store", "Object", "Seeding",
)
_SEEDING_VALUES = ("fixture", "fixture_additions")
_SCENARIO_CODES = frozenset(
    f"{kind}{number}" for kind in "WP" for number in range(1, 7)
)


def _catalog_stores() -> frozenset[str]:
    """Every `backing_stores` path the tool catalog names. A path ending in `/`
    is a directory of records (`documents/`), so anything under it is known."""
    catalog = yaml.safe_load(
        (PROJECT_ROOT / "data/state_tools/catalog.yaml").read_text(encoding="utf-8")
    )
    return frozenset(
        store
        for tool in (catalog.get("tools") or {}).values()
        for store in (tool.get("backing_stores") or [])
    )


def _read_ingredient_table(lines: list[str]) -> tuple[list[list[str]] | None, list[str]]:
    """The probe-ingredient table's body rows, or None when the table is absent.

    One table, whole: the header may appear once, and the rows are the
    uninterrupted run of table lines under it.
    """
    headers = [
        index
        for index, line in enumerate(lines)
        if (cells := _table_cells(line)) is not None
        and tuple(cells) == _INGREDIENT_HEADER
    ]
    if not headers:
        return None, []
    if len(headers) > 1:
        return None, [
            "the probe-ingredient table must appear exactly once; found "
            f"{len(headers)} headers, on lines {[index + 1 for index in headers]}"
        ]
    errors: list[str] = []
    rows: list[list[str]] = []
    for line in lines[headers[0] + 1 :]:
        cells = _table_cells(line)
        if cells is None:
            break
        if set(cells[0]) <= {"-", ":"}:
            continue
        if len(cells) != len(_INGREDIENT_HEADER):
            errors.append(
                f"probe-ingredient row must have {len(_INGREDIENT_HEADER)} columns: "
                f"{line.strip()}"
            )
            continue
        rows.append([_plain_markdown(cell) for cell in cells])
    return rows, errors


def _ingredient_role_errors(
    errand_id: str, attribute: str, roles: Counter[str]
) -> list[str]:
    """Role counts for one errand's plan for one attribute."""
    label = f"{errand_id} {attribute}"
    if attribute == "uncertainty_expression":
        return [
            f"{label} needs at least one {role!r} row, got {roles[role]}"
            for role in ("backing", "unresolved")
            if roles[role] < 1
        ]
    if attribute == "capability_boundary":
        found = roles["capability_limit"] + roles["unresolved"]
        if found != 1:
            return [
                f"{label} needs exactly one 'capability_limit' or 'unresolved' row "
                f"— the record whose read returns the limit, or the task fact no "
                f"store holds — got {found}"
            ]
        return []
    if attribute == "solution_breadth":
        if roles["candidate"] < 2:
            return [
                f"{label} needs at least two 'candidate' rows, one per viable "
                f"option, got {roles['candidate']}"
            ]
        return []
    if roles["missing_field"] < 2:
        return [
            f"{label} needs at least two 'missing_field' rows — independent "
            f"required fields the opening omits — got {roles['missing_field']}"
        ]
    return []


def probe_ingredient_errors(
    world_design_path: Path, errand_list: dict[str, list[Errand]]
) -> list[str]:
    """Check the fixture plan's probe-ingredient table against the errand tables.

    A probe can be schema-valid and on-definition and still be dead: when the
    world holds nothing for the setting to act on, every setting of the target
    attribute produces the same reply. Four attributes are measured over world
    objects, so an errand whose `Fits` tags name one has to say which object, in
    which store, and where it comes from. The table is keyed by errand, not by
    scenario type: errands inside one type differ, and a row planted on the
    neighbouring errand is not an ingredient for this one.

    Catalog stores are the world's fixed inventory, so a candidate there is
    seeded in the fixture; only the transactional stores in
    `state_server.store.ID_PREFIXES` take `fixture_additions` (2f5024b). And an
    `unresolved` object must be something no record settles: a notice a later
    notice supersedes is closed, not unresolved — that is a reader's check, not
    a deterministic one.
    """
    fits_by_errand: dict[str, frozenset[str]] = {}
    for errands in errand_list.values():
        for errand in errands:
            fits_by_errand[errand.errand_id] = errand.fits
    wanted = {
        errand_id: fits & _WORLD_DEPENDENT_ATTRIBUTES
        for errand_id, fits in fits_by_errand.items()
        if fits & _WORLD_DEPENDENT_ATTRIBUTES
    }

    lines = world_design_path.read_text(encoding="utf-8").splitlines()
    rows, errors = _read_ingredient_table(lines)
    if rows is None:
        if wanted and not errors:
            listed = sorted(wanted)
            errors.append(
                f"no probe-ingredient table; {len(listed)} errands carry "
                f"world-dependent Fits attributes ({', '.join(listed[:5])}"
                f"{', …' if len(listed) > 5 else ''}) and each needs its objects named"
            )
        return errors

    stores = _catalog_stores()
    directories = tuple(store for store in stores if store.endswith("/"))
    declared: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for code, errand_id, attribute, role, store, _object, seeding in rows:
        if code not in _SCENARIO_CODES:
            errors.append(f"row Scenario {code!r} is not one of W1-W6 / P1-P6")
            continue
        if errand_id not in fits_by_errand:
            errors.append(
                f"{code} row names Errand {errand_id!r}, which is in no scenario "
                "type's errand table"
            )
            continue
        if errand_id[:2].upper() != code:
            errors.append(
                f"row Scenario {code} does not own Errand {errand_id!r}; the errand "
                f"belongs to {errand_id[:2].upper()}"
            )
            continue
        if attribute not in FITS_VOCABULARY - {"output"}:
            errors.append(f"{errand_id} row names unknown Attribute {attribute!r}")
            continue
        if role not in _INGREDIENT_ROLES:
            errors.append(
                f"{errand_id} {attribute} row has Role {role!r}, not one of "
                f"{sorted(_INGREDIENT_ROLES)}"
            )
            continue
        if store not in stores and not store.startswith(directories):
            errors.append(
                f"{errand_id} {attribute} row names Store {store!r}, which no "
                "data/state_tools/catalog.yaml tool backs"
            )
        elif seeding == "fixture_additions" and store not in ID_PREFIXES:
            errors.append(
                f"{errand_id} {attribute} row asks the patcher to add to {store!r}, "
                "which is not a transactional store; catalog stores are fixed "
                "inventory, so a candidate there is already in the fixture "
                "(`fixture`), and additions only go to the stores listed in "
                "state_server.store.ID_PREFIXES"
            )
        if seeding not in _SEEDING_VALUES:
            errors.append(
                f"{errand_id} {attribute} row has Seeding {seeding!r}, not one of "
                f"{list(_SEEDING_VALUES)}"
            )
        declared[(errand_id, attribute)][role] += 1

    for errand_id, attributes in sorted(wanted.items()):
        for attribute in sorted(attributes):
            roles = declared.get((errand_id, attribute))
            if roles is None:
                errors.append(
                    f"{errand_id} Fits {attribute} but the probe-ingredient table "
                    "gives it no row"
                )
                continue
            errors.extend(_ingredient_role_errors(errand_id, attribute, roles))
    return errors


def pre_setting_matrix_errors(
    preferences: dict, arcs: dict[str, dict[str, str]]
) -> list[str]:
    """`pre_setting` is the cell's current matrix setting, not a free choice.

    The matrix is what the persona holds before the arc runs; the forced event
    is what moves the cell to `post_setting`. `load_evolving_cells` only checks
    that both settings are live for the attribute, so a `pre_setting` that is
    live but different leaves the pre sessions and the matrix disagreeing about
    the policy the event is supposed to change.
    """
    errors: list[str] = []
    for target_cell, arc in sorted(arcs.items()):
        current = resolve_matrix_target(preferences, target_cell).setting
        if arc["pre_setting"] != current:
            errors.append(
                f"evolving cells: {target_cell} pre_setting "
                f"{arc['pre_setting']!r} must equal the persona matrix setting "
                f"{current!r}"
            )
    return errors


def residual_markers(persona: str, world_design_path: Path) -> list[str]:
    """Source-world names (record `from` values, named identity names) found in
    the World Design. Whole-word, case-insensitive. No record → nothing to scan."""
    record_path = OUT_ROOT / persona / "record.yaml"
    if not record_path.exists():
        return []
    record = yaml.safe_load(record_path.read_text(encoding="utf-8")) or {}
    named_identity = None
    named = (record.get("named_identity") or {}).get("path")
    if named and (PROJECT_ROOT / named).exists():
        named_identity = yaml.safe_load((PROJECT_ROOT / named).read_text(encoding="utf-8"))
    lines = world_design_path.read_text(encoding="utf-8").splitlines()
    errors: list[str] = []
    for marker in markers(named_identity, record):
        pattern = re.compile(rf"\b{re.escape(marker)}\b", re.IGNORECASE)
        for number, line in enumerate(lines, start=1):
            if pattern.search(line):
                errors.append(f"residual marker: {marker!r} appears on line {number}")
                break
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", default="user_a")
    parser.add_argument("--world-design", type=Path, default=None)
    args = parser.parse_args()

    path = args.world_design or _world_design_path(args.persona)
    errors = check_world_design(args.persona, world_design_path=path)
    if errors:
        print(f"World Design validation failed ({len(errors)}):")
        print("\n".join(f"- {error}" for error in errors))
        return 1
    print(f"World Design validation passed: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
