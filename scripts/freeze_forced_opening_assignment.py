"""Deal one persona's forced (``evolving_event``) openings into
``Authoring/outline/drafts/<persona>/forced_opening_assignment.yaml``.

A forced opening is dealt before generation exactly as a normal one is, so that the
five forced events of a persona cannot all land on the same pattern. The deal is
frozen: a persona that already has the file is refused, because the generated
`task.background` of every forced entry was written to fit the opening it was dealt.

``--record-existing`` writes the file from the openings the persona's Outline already
carries instead of dealing fresh ones, for a persona generated before the deal existed
whose forced openings already satisfy the corpus gate.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from scripts.assign_opening_patterns import (
    build_forced_opening_assignment,
    forced_pattern_seed,
    validate_frozen_forced_opening,
)
from scripts.validate_outline import (
    PERSONAS_DIR,
    PROJECT_ROOT,
    _matrix_cells,
    _parse_timeline,
    _timeline_path,
    _world_design_path,
    forced_opening_assignment_path,
)
from scripts.persona_matrix import load_preference_matrix_yaml


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _forced_slots(persona: str) -> list[int]:
    """This persona's ``evolving_event`` acc numbers, in Timeline order."""
    preferences = load_preference_matrix_yaml(PERSONAS_DIR / f"{persona}_preferences.yaml")
    rows = _parse_timeline(_timeline_path(persona), valid_cells=_matrix_cells(preferences))
    return [acc for acc in sorted(rows) if rows[acc].session_type == "evolving_event"]


def _outline_forced_openings(persona: str) -> dict[str, str]:
    """The opening each generated forced Outline entry carries."""
    path = PROJECT_ROOT / "Authoring/outline/drafts" / persona / "outline.yaml"
    if not path.is_file():
        raise SystemExit(f"{persona}: --record-existing needs an Outline at {path}")
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    carried: dict[str, str] = {}
    for session in data.get("sessions") or []:
        identity = session.get("identity") or {}
        if identity.get("session_type") != "evolving_event":
            continue
        opening = (session.get("task") or {}).get("opening")
        if isinstance(opening, str):
            carried[f"acc_{int(identity['acc_num']):03d}"] = opening
    return carried


def _write(persona: str, assignment: dict[str, str]) -> Path:
    path = forced_opening_assignment_path(persona)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"persona: {persona}",
        f"frozen_at: {datetime.now().astimezone().date().isoformat()}",
        f"timeline_sha256: {_sha256(_timeline_path(persona))}",
        f"world_design_sha256: {_sha256(_world_design_path(persona))}",
        "forced_opening:",
    ]
    for key in sorted(assignment):
        lines.append(f"  {int(key.removeprefix('acc_'))}: {assignment[key]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", required=True)
    parser.add_argument(
        "--record-existing",
        action="store_true",
        help="freeze the Outline's current forced openings instead of dealing fresh ones",
    )
    args = parser.parse_args(argv)
    persona = args.persona

    path = forced_opening_assignment_path(persona)
    if path.is_file():
        print(f"{persona}: {path} already exists; the forced deal is frozen. Nothing written.")
        return 1

    forced = _forced_slots(persona)
    if args.record_existing:
        assignment = _outline_forced_openings(persona)
        source = "the Outline's current forced openings"
    else:
        assignment = build_forced_opening_assignment(forced, seed=forced_pattern_seed(persona))
        source = f"a fresh deal (seed {forced_pattern_seed(persona)})"
    validate_frozen_forced_opening(assignment, forced)

    print(f"{persona}: {len(assignment)} forced opening(s) from {source}")
    for key in sorted(assignment):
        print(f"  {key}: {assignment[key]}")
    print(f"wrote {_write(persona, assignment)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
