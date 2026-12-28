"""Freeze the opening assignment of one persona into ``Authoring/outline/drafts/<persona>/opening_assignment.yaml``.

Without a frozen file the script deals exactly as ``build_opening_assignment`` does
today and writes the result. With one, every frozen entry is kept except the accs named
by ``--redeal`` (and any acc the file is missing), which are taken from a fresh deal.
A before/after diff is printed either way. When the persona already has an Outline, the
assignment about to be written must equal the opening each generated entry carries; a
mismatch stops the script without writing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from scripts.assign_opening_patterns import (
    build_opening_assignment,
    redeal_frozen_opening,
    validate_frozen_opening,
)
from scripts.validate_outline import (
    PERSONAS_DIR,
    PROJECT_ROOT,
    _matrix_cells,
    _parse_timeline,
    _timeline_path,
    _world_design_path,
    load_frozen_opening_assignment,
    opening_assignment_path,
)
from scripts.persona_matrix import load_preference_matrix_yaml
from scripts.preference_operational import resolve_attribute_bundle


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _timeline_slots(persona: str) -> tuple[list[int], list[int]]:
    """Return ``(normal acc numbers, environment-triggered acc numbers)``."""
    preferences = load_preference_matrix_yaml(PERSONAS_DIR / f"{persona}_preferences.yaml")
    rows = _parse_timeline(_timeline_path(persona), valid_cells=_matrix_cells(preferences))
    normal = [acc for acc in sorted(rows) if rows[acc].session_type != "evolving_event"]
    pinned = [
        acc
        for acc in normal
        if resolve_attribute_bundle(target_cell=rows[acc].target_cell).contract_class
        == "triggered_interaction"
    ]
    return normal, pinned


def _outline_openings(persona: str) -> dict[str, str] | None:
    """The opening each generated Outline entry carries, or None without an Outline."""
    path = PROJECT_ROOT / "Authoring/outline/drafts" / persona / "outline.yaml"
    if not path.is_file():
        return None
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    carried: dict[str, str] = {}
    for session in data.get("sessions") or []:
        identity = session.get("identity") or {}
        if identity.get("session_type") == "evolving_event":
            continue
        opening = (session.get("task") or {}).get("opening")
        if isinstance(opening, str):
            carried[f"acc_{int(identity['acc_num']):03d}"] = opening
    return carried


def _write(persona: str, assignment: dict[str, str]) -> Path:
    path = opening_assignment_path(persona)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"persona: {persona}",
        f"frozen_at: {datetime.now().astimezone().date().isoformat()}",
        f"timeline_sha256: {_sha256(_timeline_path(persona))}",
        f"world_design_sha256: {_sha256(_world_design_path(persona))}",
        "opening:",
    ]
    for key in sorted(assignment):
        lines.append(f"  {int(key.removeprefix('acc_'))}: {assignment[key]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", required=True)
    parser.add_argument("--redeal", default="", help="comma-separated acc numbers to re-deal")
    parser.add_argument(
        "--from-json",
        type=Path,
        default=None,
        help='seed the frozen mapping from a JSON dump {"acc_001": "explicit_request"}',
    )
    args = parser.parse_args(argv)
    persona = args.persona
    redeal = {int(token) for token in args.redeal.split(",") if token.strip()}

    normal, pinned = _timeline_slots(persona)

    if args.from_json is not None:
        raw = json.loads(args.from_json.read_text(encoding="utf-8"))
        before = {
            f"acc_{int(str(acc).removeprefix('acc_')):03d}": str(value)
            for acc, value in raw.items()
        }
    else:
        before = load_frozen_opening_assignment(persona)

    if before is None:
        after = build_opening_assignment(normal, pinned)
        print(f"{persona}: no frozen file, dealt {len(after)} accs from scratch")
    else:
        after = redeal_frozen_opening(before, normal, pinned, redeal)
        changed = [acc for acc in normal if before.get(f"acc_{acc:03d}") != after[f"acc_{acc:03d}"]]
        print(f"{persona}: {len(changed)} acc(s) changed vs the previous assignment")
        for acc in changed:
            was = before.get(f"acc_{acc:03d}")
            print(f"  acc_{acc:03d}: {was or '(missing)'} -> {after[f'acc_{acc:03d}']}")
    validate_frozen_opening(after, normal, pinned)

    carried = _outline_openings(persona)
    if carried:
        drift = sorted(key for key in after if carried.get(key, after[key]) != after[key])
        if drift:
            print(
                f"{persona}: the Outline already carries a different opening for "
                f"{len(drift)} acc(s); nothing written. This is an author decision."
            )
            for key in drift:
                print(f"  {key}: outline {carried[key]} vs assignment {after[key]}")
            return 1

    path = _write(persona, after)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
