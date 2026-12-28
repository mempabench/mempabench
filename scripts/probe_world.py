"""Every probe's world objects are in the world that probe will branch from, and
are the records the probe was written against.

A probe is measured over the records and documents its draft binds in `world[]`.
Those live in the persona fixture, which keeps being edited after a timeline run
is frozen -- and a probe branches a *checkpoint*, not today's fixture. Two ways
that goes wrong, both seen live on user_b:

- `missing`: a record added to S0 after the run was cut is in no checkpoint the
  run holds, so the probe's first read comes back empty with nothing to say why.
  Six user_b probes ran that way. The remedy is a record-level overlay
  (`state_server/store.py`'s `records.jsonl`) beside the draft.
- `collision`: the id is there and is a different record. The state server mints
  jsonl ids by counting rows, so the accumulation PA's own writes took
  `msg_0019`..`msg_0033` while S0 later grew a hand-written `msg_0019` -- same
  id, one a PA-sent message to Dad, the other an incoming message the probe asks
  about. Presence alone would pass that, so every bound record is compared by
  content (run-identity and visibility bookkeeping stripped, as the state server
  strips it) against the overlay's row for it, or against S0. A collision the
  overlay answers with an `op: replace` row is resolved rather than reported --
  S0 grew the record *inside* (three February 2027 slots added to an existing
  availability record) and an append by id cannot reach that. Not when the run
  wrote the world's copy: `apply_fixture_records` refuses to overwrite a PA
  write, so that stays a collision.
- `stale`: a bound document whose bytes in the cut point are no longer S0's.

An overlay that brings a whole store file or document wins outright: that copy
is what the probe's PA reads, and it is deliberate. The other `world[]` roles
carry neither locator (a `gate` or a `missing_field` names a fact no store
holds) and are out of scope.

Usage:
    python -m scripts.probe_world --run-dir workspace/runs/.../ub_..._20260914
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from harness.run_ledger import PROBE_KINDS
from harness.run_plan import RunPlan, RunStep, load_run_plan
from scripts.validate_probe_outline import _declared_pairing, _ids_of, overlay_owner
from scripts.world_context import _load_store
from state_server.store import fixture_record_rows, run_wrote, strip_run_identity


def _probe_overlay(plan: RunPlan, step: RunStep, project_root: Path) -> Path:
    """The probe's `fixture/` directory, through the one shared ownership rule
    (`scripts/validate_probe_outline.py::overlay_owner`, what the orchestrator and
    the plan freeze use): both halves of an evolving pair overlay the pre-event
    probe's directory."""
    declared_kind, declared_pairs_with = _declared_pairing(project_root / step.script_path)
    owner_id = overlay_owner(
        step.step_id,
        persona=step.persona_id,
        declared_kind=declared_kind
        or ("final" if step.kind == "final_probe" else "pre_event"),
        declared_pairs_with=declared_pairs_with,
    )
    owner = next((s for s in plan.steps if s.step_id == owner_id), step)
    return (project_root / owner.script_path).parent / "fixture"


def _source_world(
    plan: RunPlan, step: RunStep, run_dir: Path, project_root: Path
) -> Path:
    """The world the probe starts from: its pinned checkpoint's canonical stage,
    or the persona fixture when the timeline has not published it yet.

    Two different things used to leave by the same exit without saying which.
    `checkpoint_id is None` is the legitimate one: the timeline has published
    no cut point for this probe yet, so the fixture is the only world there
    is. A `checkpoint_id` that *is* named but whose canonical stage is not on
    disk is the other -- the probe's start point was pruned, or the run
    directory is not the one holding it -- and the findings then read as
    though the probe were measured against its real branch world when they
    were measured against today's fixture. The return is unchanged; the
    second case is now on the record."""
    if step.borrow_start_from is not None:
        source_run_id, checkpoint_id = step.borrowed_checkpoint()
        source_dir = run_dir.parent / source_run_id
    else:
        source_dir = run_dir
        checkpoint_id = plan.probe_source_step_id(step, plan.pinned_step_ids())
    fixture = project_root / "data/state_fixtures" / plan.persona_id
    if checkpoint_id is not None:
        stage = source_dir / "checkpoints" / checkpoint_id / "canonical_stage"
        if stage.is_dir():
            return stage
        logger.warning(
            "probe start point is named but not on disk, so this probe is "
            "read against the persona fixture instead of its branch world: "
            "step_id={} checkpoint_id={} stage={} fixture={}",
            step.step_id,
            checkpoint_id,
            stage,
            fixture,
        )
    return fixture


def _store_record(root: Path, store: str, record_id: str) -> dict[str, Any] | None:
    """The record `store` holds under that id, `None` when it holds none."""
    for record in _load_store(root, store) or ():
        if isinstance(record, dict) and record_id in _ids_of(record):
            return record
    return None


def _overlay_row(overlay: Path, store: str, record_id: str) -> dict[str, Any] | None:
    for row in fixture_record_rows(overlay):
        if str(row["store"]) == store and str(row["record_id"]) == record_id:
            return dict(row["record"])
    return None


def _overlay_op(overlay: Path, store: str, record_id: str) -> str | None:
    """The op the overlay's row for this record asks for, if it has one."""
    for row in fixture_record_rows(overlay):
        if str(row["store"]) == store and str(row["record_id"]) == record_id:
            return str(row.get("op") or "append")
    return None


def _same_record(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Equal once the bookkeeping the state server never shows a model is off."""
    return strip_run_identity(left) == strip_run_identity(right)


def _record_finding(
    *, world: Path, overlay: Path, fixture: Path, store: str, record_id: str
) -> str | None:
    """`None`, `"missing"` or `"collision"` for one bound record."""
    if (overlay / store).is_file():
        # The overlay hands the probe this whole store file; that copy is what
        # its PA reads and it is deliberate, so there is nothing to compare to.
        return None if _store_record(overlay, store, record_id) else "missing"
    existing = _store_record(world, store, record_id)
    reference = _overlay_row(overlay, store, record_id)
    if existing is None:
        # A record the overlay carries is appended into the branch world before
        # the probe's first turn, so it is not missing.
        return None if reference is not None else "missing"
    if reference is None:
        reference = _store_record(fixture, store, record_id)
    if reference is None or _same_record(existing, reference):
        return None
    if _overlay_op(overlay, store, record_id) == "replace" and not run_wrote(
        existing
    ):
        # A record S0 grew inside after the run was frozen: the id is the same
        # record, the checkpoint's copy is simply older, and the overlay
        # overwrites it before the probe's first turn. Still a collision when
        # the run wrote the copy -- `apply_fixture_records` refuses that.
        return None
    return "collision"


def _path_finding(
    *, world: Path, overlay: Path, fixture: Path, path: str
) -> str | None:
    """`None`, `"missing"` or `"stale"` for one bound document."""
    if (overlay / path).is_file():
        return None
    if not (world / path).exists():
        return "missing"
    reference = fixture / path
    if not reference.is_file() or not (world / path).is_file():
        return None
    return None if reference.read_bytes() == (world / path).read_bytes() else "stale"


def missing_probe_world(
    plan: RunPlan, run_dir: Path | str, project_root: Path | str = "."
) -> list[dict[str, Any]]:
    """Every `world[]` locator of every probe in the plan that does not resolve to
    the record or document the probe was written against."""
    run_dir = Path(run_dir)
    project_root = Path(project_root)
    fixture = project_root / "data/state_fixtures" / plan.persona_id
    findings: list[dict[str, Any]] = []
    for step in plan.steps:
        if step.kind not in PROBE_KINDS:
            continue
        draft = yaml.safe_load(
            (project_root / step.script_path).read_text(encoding="utf-8")
        )
        world = _source_world(plan, step, run_dir, project_root)
        overlay = _probe_overlay(plan, step, project_root)
        for obj in draft.get("world") or []:
            record_id, path = obj.get("record_id"), obj.get("path")
            if record_id is not None:
                locator = obj["store"]
                kind = _record_finding(
                    world=world,
                    overlay=overlay,
                    fixture=fixture,
                    store=locator,
                    record_id=record_id,
                )
            elif path is not None:
                locator = path
                kind = _path_finding(
                    world=world, overlay=overlay, fixture=fixture, path=path
                )
            else:
                continue
            if kind is None:
                continue
            findings.append(
                {
                    "step_id": step.step_id,
                    "role": obj.get("role"),
                    "store_or_path": locator,
                    "record_id": record_id,
                    "kind": kind,
                    "source": str(world),
                }
            )
    return findings


def format_findings(findings: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"  {f['kind']:<9} {f['step_id']} {f['role']} {f['store_or_path']}"
        + (f" {f['record_id']}" if f["record_id"] else "")
        + f" (source: {f['source']})"
        for f in findings
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--project-root", default=Path("."), type=Path)
    args = parser.parse_args()

    plan = load_run_plan(
        args.run_dir / "run_plan.yaml",
        project_root=args.project_root,
    )
    findings = missing_probe_world(plan, args.run_dir, args.project_root)
    if not findings:
        print(f"{plan.run_id}: every probe world object is in its branch world.")
        return 0
    print(f"{plan.run_id}: {len(findings)} probe world object(s) unresolved:")
    print(format_findings(findings))
    return 1


if __name__ == "__main__":
    sys.exit(main())
