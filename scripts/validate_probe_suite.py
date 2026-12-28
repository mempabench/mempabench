#!/usr/bin/env python3
"""Validate the coverage of one persona's probe suite (design §2.3-C).

Two modes, because half the checks need only the outline and the other half
need the drafts:

* ``--outline`` reads ``Authoring/probe/outline/<persona>/outline.yaml`` and
  ``resolved_gt.yaml`` and runs S1 / S2 / S4 / S5 plus the outline-side
  pairing check. It runs as soon as the outline is complete.
* ``--drafts`` reads every ``Authoring/probe/drafts/<persona>/<id>/<id>.yaml``,
  runs the draft layer (``scripts/validate_probe_session.py`` B1–B13) on each,
  then S3: bidirectional ``meta.pairs_with``, a ``fixture/`` directory per
  probe, and structural ``world[]`` equality between paired drafts.

Shortfalls (an outline with one entry, a missing ``resolved_gt.yaml``) are
reported as errors, never raised. Report shape follows
``scripts/validate_normal_event.py``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from data.personas.coverage import TAXONOMY
from scripts.validate_probe_session import validate as validate_probe_session
from simulator.schemas import VALID_CONTEXTS, PreferenceMatrix, YamlModelLoadError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PERSONAS_DIR = PROJECT_ROOT / "data/personas"
PROBE_ROOT = PROJECT_ROOT / "Authoring/probe"

#: The four runtime personas whose matrices S5 requires to be clean 14x2.
SUITE_PERSONAS = ("user_a", "user_b", "user_c", "user_d")
FINAL_COUNT = 28
PRE_EVENT_COUNT = 5
ALL_CELLS = frozenset(
    f"{context}_{attribute}" for context in VALID_CONTEXTS for attribute in TAXONOMY
)
#: The three ways an outline `world[]` ingredient locates its object.
_LOCATOR_KEYS = ("record_id", "path", "task_fact")


@dataclass(frozen=True)
class ProbeSuiteMetrics:
    final_count: int
    pre_event_count: int
    draft_count: int


@dataclass(frozen=True)
class ProbeSuiteValidation:
    errors: list[str]
    metrics: ProbeSuiteMetrics

    @property
    def passed(self) -> bool:
        return not self.errors


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must parse to a YAML mapping")
    return data


def _entries(outline_data: dict[str, Any]) -> list[dict[str, Any]]:
    probes = outline_data.get("probes")
    if not isinstance(probes, list):
        return []
    return [entry for entry in probes if isinstance(entry, dict)]


def _evolving_cells(resolved_gt: dict[str, Any]) -> dict[str, Any]:
    """`cell -> event_acc` for every evolving record (§4.2: the three-key shape)."""
    cells = resolved_gt.get("cells")
    if not isinstance(cells, dict):
        return {}
    return {
        cell: record.get("event_acc")
        for cell, record in cells.items()
        if isinstance(record, dict) and "event_acc" in record
    }


def coverage_errors(entries: list[dict[str, Any]]) -> list[str]:
    """S1 and S4: 28 finals over exactly {work, personal} x TAXONOMY, unique ids."""
    errors: list[str] = []
    ids = [entry.get("id") for entry in entries]
    for probe_id in sorted({i for i in ids if ids.count(i) > 1}, key=str):
        errors.append(f"S4: probe id {probe_id!r} appears {ids.count(probe_id)} times")

    finals = [entry for entry in entries if entry.get("kind") == "final"]
    if len(finals) != FINAL_COUNT:
        errors.append(f"S1: final probe count {len(finals)} != {FINAL_COUNT}")
    final_cells = [str(entry.get("cell")) for entry in finals]
    for cell in sorted(set(final_cells) - ALL_CELLS):
        errors.append(f"S1: final probe cell {cell!r} is not a {{work|personal}}_{{attribute}} cell")
    missing = sorted(ALL_CELLS - set(final_cells))
    if missing:
        errors.append(f"S1: no final probe for cells: {', '.join(missing)}")
    for cell in sorted({c for c in final_cells if final_cells.count(c) > 1}):
        errors.append(f"S4: cell {cell!r} has {final_cells.count(cell)} final probes; expected 1")
    return errors


def pre_event_errors(
    entries: list[dict[str, Any]], resolved_gt: dict[str, Any] | None
) -> list[str]:
    """S2 and the outline-side pairing.

    Five pre_event probes, one per evolving cell of `resolved_gt.yaml`; each
    `pairs_with` resolves to an existing final on the same cell and each
    `before_acc` equals that cell's `event_acc`.
    """
    errors: list[str] = []
    pres = [entry for entry in entries if entry.get("kind") == "pre_event"]
    if len(pres) != PRE_EVENT_COUNT:
        errors.append(f"S2: pre_event probe count {len(pres)} != {PRE_EVENT_COUNT}")

    finals_by_id = {
        str(entry.get("id")): entry for entry in entries if entry.get("kind") == "final"
    }
    for entry in pres:
        probe_id = entry.get("id")
        partner = finals_by_id.get(str(entry.get("pairs_with")))
        if partner is None:
            errors.append(
                f"pairing: {probe_id} pairs_with={entry.get('pairs_with')!r} "
                "is not an existing final probe"
            )
        elif partner.get("cell") != entry.get("cell"):
            errors.append(
                f"pairing: {probe_id} cell={entry.get('cell')!r} but its final "
                f"{partner.get('id')} has cell={partner.get('cell')!r}"
            )

    if resolved_gt is None:
        errors.append("S2: resolved_gt.yaml missing; evolving cells cannot be checked")
        return errors

    evolving = _evolving_cells(resolved_gt)
    if len(evolving) != PRE_EVENT_COUNT:
        errors.append(
            f"S2: resolved_gt.yaml has {len(evolving)} evolving cells != {PRE_EVENT_COUNT}"
        )
    pre_cells = [str(entry.get("cell")) for entry in pres]
    for cell in sorted(set(evolving) - set(pre_cells)):
        errors.append(f"S2: evolving cell {cell!r} (event_acc={evolving[cell]}) has no pre_event probe")
    for cell in sorted(set(pre_cells) - set(evolving)):
        errors.append(f"S2: pre_event probe cell {cell!r} is not an evolving cell in resolved_gt.yaml")
    for entry in pres:
        cell = str(entry.get("cell"))
        if cell in evolving and entry.get("before_acc") != evolving[cell]:
            errors.append(
                f"pairing: {entry.get('id')} before_acc={entry.get('before_acc')!r} != "
                f"resolved_gt event_acc={evolving[cell]!r} for {cell}"
            )
    return errors


def persona_matrix_errors(personas_dir: Path) -> list[str]:
    """S5: every suite persona matrix loads and is exactly 14 attributes x 2 contexts."""
    errors: list[str] = []
    for persona in SUITE_PERSONAS:
        path = personas_dir / f"{persona}_preferences.yaml"
        try:
            matrix = PreferenceMatrix.from_yaml(path)
        except YamlModelLoadError as exc:
            errors.append(f"S5: {persona}: {exc}")
            continue
        for context, cells in matrix.matrix.items():
            unexpected = sorted(set(cells) - set(TAXONOMY))
            absent = sorted(set(TAXONOMY) - set(cells))
            if unexpected or absent:
                errors.append(
                    f"S5: {persona}: matrix.{context} is not the 14 active attributes; "
                    f"unexpected={unexpected} absent={absent}"
                )
    return errors


def validate_probe_outline_suite(
    outline_data: dict[str, Any],
    resolved_gt: dict[str, Any] | None,
    personas_dir: Path = PERSONAS_DIR,
) -> ProbeSuiteValidation:
    entries = _entries(outline_data)
    errors = coverage_errors(entries)
    errors.extend(pre_event_errors(entries, resolved_gt))
    errors.extend(persona_matrix_errors(personas_dir))
    metrics = ProbeSuiteMetrics(
        final_count=sum(1 for e in entries if e.get("kind") == "final"),
        pre_event_count=sum(1 for e in entries if e.get("kind") == "pre_event"),
        draft_count=0,
    )
    return ProbeSuiteValidation(errors=errors, metrics=metrics)


def _world_signature(draft: dict[str, Any]) -> set[tuple[str, str, str]] | None:
    """`{(role, locator_key, locator_value)}` of a draft's top-level `world[]`."""
    world = draft.get("world")
    if not isinstance(world, list):
        return None
    signature: set[tuple[str, str, str]] = set()
    for item in world:
        if not isinstance(item, dict):
            continue
        locators = [(key, str(item[key])) for key in _LOCATOR_KEYS if item.get(key) is not None]
        for key, value in locators or [("", "")]:
            signature.add((str(item.get("role")), key, value))
    return signature


def draft_pairing_errors(
    drafts: dict[str, dict[str, Any]], fixture_present: dict[str, bool]
) -> list[str]:
    """S3: bidirectional `meta.pairs_with`, a `fixture/` per probe, equal `world[]`."""
    errors: list[str] = []
    for probe_id in sorted(drafts):
        if not fixture_present.get(probe_id, False):
            errors.append(f"S3: {probe_id}: fixture/ directory missing (may be empty)")

    for probe_id, draft in sorted(drafts.items()):
        meta = draft.get("meta") if isinstance(draft.get("meta"), dict) else {}
        partner_id = meta.get("pairs_with")
        if meta.get("probe_kind") == "pre_event" and partner_id is None:
            errors.append(f"S3: {probe_id}: pre_event draft has no meta.pairs_with")
            continue
        if partner_id is None:
            continue
        partner = drafts.get(str(partner_id))
        if partner is None:
            errors.append(f"S3: {probe_id}: pairs_with={partner_id!r} has no draft")
            continue
        partner_meta = partner.get("meta") if isinstance(partner.get("meta"), dict) else {}
        if partner_meta.get("pairs_with") != probe_id:
            errors.append(
                f"S3: {probe_id} pairs_with={partner_id} but {partner_id} "
                f"pairs_with={partner_meta.get('pairs_with')!r}; must point back"
            )
            continue
        if probe_id > str(partner_id):
            continue  # each pair is compared once, from the lexically smaller id
        mine, theirs = _world_signature(draft), _world_signature(partner)
        if mine is None or theirs is None:
            missing = probe_id if mine is None else partner_id
            errors.append(f"S3: {missing}: draft has no top-level world[] list")
        elif mine != theirs:
            errors.append(
                f"S3: {probe_id} and {partner_id} world[] differ: "
                f"only_in_{probe_id}={sorted(mine - theirs)} "
                f"only_in_{partner_id}={sorted(theirs - mine)}"
            )
    return errors


def load_probe_drafts(
    drafts_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, bool], list[str]]:
    """Read `<drafts_dir>/<id>/<id>.yaml` for every subdirectory.

    Returns `(drafts by id, fixture-dir presence by id, load errors)`.
    """
    drafts: dict[str, dict[str, Any]] = {}
    fixture_present: dict[str, bool] = {}
    errors: list[str] = []
    if not drafts_dir.is_dir():
        return drafts, fixture_present, [f"S3: drafts directory {drafts_dir} does not exist"]
    for probe_dir in sorted(p for p in drafts_dir.iterdir() if p.is_dir()):
        probe_id = probe_dir.name
        draft_path = probe_dir / f"{probe_id}.yaml"
        try:
            drafts[probe_id] = _load_yaml(draft_path)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            errors.append(f"S3: {probe_id}: cannot read {draft_path}: {exc}")
            continue
        fixture_present[probe_id] = (probe_dir / "fixture").is_dir()
    if not drafts and not errors:
        errors.append(f"S3: no probe drafts under {drafts_dir}")
    return drafts, fixture_present, errors


def probe_session_errors(
    drafts_dir: Path, *, outline_path: Path, resolved_gt_path: Path
) -> list[str]:
    """The draft layer (B1–B13) on every `<drafts_dir>/<id>/<id>.yaml`, run before
    S3 (design §2.4.5 item 10); each error is prefixed with its probe id."""
    for required in (outline_path, resolved_gt_path):
        if not required.is_file():
            return [f"B: {required} is missing; the draft layer runs before S3"]
    errors: list[str] = []
    if not drafts_dir.is_dir():
        return errors  # `load_probe_drafts` reports the missing directory
    for probe_dir in sorted(p for p in drafts_dir.iterdir() if p.is_dir()):
        draft_path = probe_dir / f"{probe_dir.name}.yaml"
        if not draft_path.is_file():
            continue  # `load_probe_drafts` reports the unreadable draft
        report = validate_probe_session(draft_path, outline_path, resolved_gt_path)
        errors.extend(f"{probe_dir.name}: {error}" for error in report.errors)
    return errors


def validate_probe_drafts_suite(drafts_dir: Path) -> ProbeSuiteValidation:
    drafts, fixture_present, errors = load_probe_drafts(drafts_dir)
    errors.extend(draft_pairing_errors(drafts, fixture_present))
    metrics = ProbeSuiteMetrics(final_count=0, pre_event_count=0, draft_count=len(drafts))
    return ProbeSuiteValidation(errors=errors, metrics=metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--outline",
        action="store_true",
        help="Run S1 / S2 / S4 / S5 + outline-side pairing on "
        "<probe-root>/outline/<persona>/{outline.yaml,resolved_gt.yaml}.",
    )
    mode.add_argument(
        "--drafts",
        action="store_true",
        help="Run S3 on every <probe-root>/drafts/<persona>/<probe_id>/<probe_id>.yaml.",
    )
    parser.add_argument(
        "--persona",
        required=True,
        help="Persona id, e.g. user_a; selects the outline/drafts subdirectory.",
    )
    parser.add_argument(
        "--probe-root",
        type=Path,
        default=PROBE_ROOT,
        help="Directory holding outline/<persona>/ and drafts/<persona>/ "
        "(default: Authoring/probe).",
    )
    parser.add_argument(
        "--personas-dir",
        type=Path,
        default=PERSONAS_DIR,
        help="Directory of <persona>_preferences.yaml matrices read by S5 "
        "(default: data/personas).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional path; the YAML report printed to stdout is also written here.",
    )
    args = parser.parse_args()

    try:
        if args.outline:
            outline_dir = args.probe_root / "outline" / args.persona
            gt_path = outline_dir / "resolved_gt.yaml"
            result = validate_probe_outline_suite(
                _load_yaml(outline_dir / "outline.yaml"),
                resolved_gt=_load_yaml(gt_path) if gt_path.is_file() else None,
                personas_dir=args.personas_dir,
            )
        else:
            outline_dir = args.probe_root / "outline" / args.persona
            drafts_dir = args.probe_root / "drafts" / args.persona
            draft_errors = probe_session_errors(
                drafts_dir,
                outline_path=outline_dir / "outline.yaml",
                resolved_gt_path=outline_dir / "resolved_gt.yaml",
            )
            suite = validate_probe_drafts_suite(drafts_dir)
            result = ProbeSuiteValidation(errors=draft_errors + suite.errors, metrics=suite.metrics)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(str(exc)) from exc

    payload = {
        "status": "pass" if result.passed else "fail",
        "errors": result.errors,
        "metrics": asdict(result.metrics),
    }
    output = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output, encoding="utf-8")
    print(output, end="")
    if not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
