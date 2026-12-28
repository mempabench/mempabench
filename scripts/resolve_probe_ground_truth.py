"""Resolve one persona's probe ground truth into ``Authoring/probe/outline/<persona>/resolved_gt.yaml``.

Stable cells come from the persona matrix (``data/personas/<persona>_preferences.yaml``);
evolving cells come from the acc outline's ``evolving_event`` entries
(``operational_source.settings``: pre = ``settings[0]``, post = ``settings[1]``) and never
from forced-event drafts. ``setting_for(kind, record)`` is the only way any consumer
(probe generator, validator, RunPlan builder, judge packer) reads a setting back out.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from scripts.outline_schema import _reject_retired
from scripts.persona_matrix import load_preference_matrix_yaml
from scripts.preference_operational import resolve_matrix_target
from scripts.probe_outline_schema import final_probe_id
from scripts.validate_outline import PERSONAS_DIR, PROJECT_ROOT, _matrix_cells

PROBE_KINDS = ("pre_event", "final")


def resolved_gt_path(persona: str) -> Path:
    return PROJECT_ROOT / "Authoring/probe/outline" / persona / "resolved_gt.yaml"


def acc_outline_path(persona: str) -> Path:
    return PROJECT_ROOT / "Authoring/outline/drafts" / persona / "outline.yaml"


def setting_for(kind: str, record: Mapping[str, Any]) -> str:
    """The GT setting a probe of `kind` is scored against, read from one cell record.

    `kind` is `pre_event` or `final`. A stable record (`setting`) answers both kinds
    with the same value; an evolving record (`pre_setting` / `post_setting` /
    `event_acc`) answers `pre_event` with `pre_setting` and `final` with `post_setting`.
    Any other record shape, or an unknown kind, is an error — never a guess.
    """
    if kind not in PROBE_KINDS:
        raise ValueError(f"probe kind must be one of {PROBE_KINDS}, got {kind!r}")
    keys = set(record)
    if keys == {"setting"}:
        value = record["setting"]
    elif keys == {"pre_setting", "post_setting", "event_acc"}:
        value = record["pre_setting"] if kind == "pre_event" else record["post_setting"]
    else:
        raise ValueError(
            "GT record must be {setting} or {pre_setting, post_setting, event_acc}, "
            f"got keys {sorted(keys)}"
        )
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"GT setting for kind={kind!r} must be a non-empty string, got {value!r}")
    return value


def resolve_ground_truth(
    preferences: Mapping[str, Any], outline: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Build the `cells` mapping: stable cells from the matrix, evolving cells from
    the outline's evolving_event entries (pre = settings[0], post = settings[1])."""
    cells: dict[str, dict[str, Any]] = {}
    for cell in sorted(_matrix_cells(preferences)):
        cells[cell] = {"setting": resolve_matrix_target(preferences, cell).setting}

    for session in outline["sessions"]:
        identity = session["identity"]
        if identity["session_type"] != "evolving_event":
            continue
        cell = identity["target_cell"]
        acc = identity["acc_num"]
        if cell not in cells:
            raise ValueError(f"acc_{acc:03d}: evolving cell {cell!r} is not in the persona matrix")
        if "event_acc" in cells[cell]:
            raise ValueError(
                f"acc_{acc:03d}: cell {cell!r} already has an evolving event at "
                f"acc_{cells[cell]['event_acc']:03d}"
            )
        source = session["operational_source"]
        settings = source["settings"]
        if len(settings) != 2:
            raise ValueError(
                f"acc_{acc:03d}: evolving_event operational_source.settings must hold "
                f"[pre, post], got {settings!r}"
            )
        pre, post = settings
        for label, value in (("pre", pre), ("post", post)):
            _reject_retired(f"acc_{acc:03d}.{label}_setting", source["attribute"], value)
        if pre == post:
            raise ValueError(f"acc_{acc:03d}: pre and post settings are both {pre!r}")
        if pre != cells[cell]["setting"]:
            raise ValueError(
                f"acc_{acc:03d}: pre setting {pre!r} disagrees with the persona matrix "
                f"{cells[cell]['setting']!r} for {cell!r}"
            )
        cells[cell] = {"pre_setting": pre, "post_setting": post, "event_acc": acc}
    return cells


def load_resolved_gt(path: Path) -> dict[str, Any]:
    """Read a resolved_gt.yaml and check every record has one of the two shapes."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"persona", "cells"}:
        raise ValueError(f"{path}: top level must be exactly {{persona, cells}}")
    for cell, record in data["cells"].items():
        for kind in PROBE_KINDS:
            try:
                setting_for(kind, record)
            except ValueError as exc:
                raise ValueError(f"{path}: cell {cell!r}: {exc}") from exc
    return data


@dataclass(frozen=True)
class PreEvent:
    probe_id: str
    cell: str
    event_acc: int
    pairs_with: str


def pre_events(resolved_gt: dict[str, Any]) -> dict[str, PreEvent]:
    """`pre_01..05` = the evolving cells of `resolved_gt.yaml` in `event_acc` order."""
    evolving = sorted(
        (record["event_acc"], cell)
        for cell, record in resolved_gt["cells"].items()
        if "event_acc" in record
    )
    return {
        f"pre_{index + 1:02d}": PreEvent(
            f"pre_{index + 1:02d}", cell, int(acc), final_probe_id(cell)
        )
        for index, (acc, cell) in enumerate(evolving)
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--persona",
        required=True,
        help="persona id, e.g. user_a; names data/personas/<persona>_preferences.yaml "
        "and Authoring/outline/drafts/<persona>/outline.yaml",
    )
    args = parser.parse_args(argv)

    preferences = load_preference_matrix_yaml(PERSONAS_DIR / f"{args.persona}_preferences.yaml")
    outline = yaml.safe_load(acc_outline_path(args.persona).read_text(encoding="utf-8"))
    cells = resolve_ground_truth(preferences, outline)

    path = resolved_gt_path(args.persona)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump({"persona": args.persona, "cells": cells}, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    load_resolved_gt(path)
    evolving = sorted(c for c, r in cells.items() if "event_acc" in r)
    print(f"wrote {path}: {len(cells)} cells, {len(evolving)} evolving ({', '.join(evolving)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
