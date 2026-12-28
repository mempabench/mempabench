#!/usr/bin/env python3
"""Merge HITL decisions with Pass 2 matrix → final persona preference file.

For each of the 30 (context, attribute) cells:
  - Pass 2 High-confidence → accept extractor setting (source: extractor_high)
  - Otherwise → look up cell in HITL queue and apply user's decision:
      * non_high + accept             → extractor_accepted
      * non_high + override           → hitl_override
      * empty_mbti_projectable + accept   → mbti_accepted
      * empty_mbti_projectable + override → hitl_override
      * empty_seed_required + seed    → seed

Validates that every queued cell has a decision and that override/seed
decisions include a final_setting. Errors (with cell list) if not ready.

Usage:
    python data/extractor/apply_decisions.py \\
        --pass2 data/extraction/alex_s01-s03_preference_pass2.json \\
        --queue "/path/to/alex_s01-s03_preference_hitl_queue.yaml" \\
        --output data/personas/alex_preferences.yaml

    # Partial re-extraction: merge only the re-extracted cells into an existing persona
    python data/extractor/apply_decisions.py \\
        --pass2 data/extraction/penny_s01-s03_preference_pass2_recells_20260906.json \\
        --queue "/path/to/penny_..._recells_20260906_hitl_queue.md" \\
        --merge-into data/personas/penny_preferences.yaml
"""
import argparse
import json
import re
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).parent.parent.parent

ALL_ATTRIBUTES = [
    "tone_formality", "verbosity", "emotional_engagement", "guidance_level",
    "reasoning_visibility", "uncertainty_expression", "process_visibility",
    "autonomy_level", "proactive_outreach", "task_expansion",
    "solution_breadth", "capability_boundary",
    "information_elicitation", "topic_management",
]
CONTEXTS = [
    "work",
    "personal",
]

VALID_DECISIONS = {
    "non_high": {"accept", "override"},
    "empty_mbti_projectable": {"accept", "override"},
    "empty_seed_required": {"seed"},
}

# Canonical attribute setting options (case-sensitive). Kept in sync with
# generate_hitl.py and data/extractor/extract.py's ATTRIBUTE_SETTINGS.
VALID_SETTINGS = {
    "tone_formality":         ["Casual", "Consultative", "Formal"],
    "verbosity":              ["Terse", "Detailed"],
    "emotional_engagement":   ["Task-focused", "Relationship-focused"],
    "guidance_level":         ["Assumed", "Guided"],
    "reasoning_visibility":   ["Show", "Hide"],
    "uncertainty_expression": ["Express", "Hide"],
    "process_visibility":     ["Silent", "Bookend", "Full narration"],
    "autonomy_level":         ["Reactive", "Self-directed", "Autonomous"],
    "proactive_outreach":     ["Low", "High"],
    "task_expansion":         ["Low", "High"],
    "solution_breadth":       ["Low", "High"],
    "capability_boundary":    ["Suggest alternatives", "Find and hand off"],
    "information_elicitation":["Infer", "Structured", "Iterative"],
    "topic_management":       ["Organize", "One-at-a-time"],
}


def _attr_from_cell_id(cell_id: str) -> str:
    """cell_id format: '<context>.<attribute>'. Context can contain underscores but no dots."""
    return cell_id.rsplit(".", 1)[-1]


YAML_BLOCK_RE = re.compile(r"```yaml\s*\n(.*?)\n```", re.DOTALL)


def load_queue(queue_path: Path) -> tuple[dict, list[dict]]:
    """Load queue from a markdown file containing one ```yaml``` block per cell.

    Returns (meta, entries). `meta` currently unused but kept for parity.
    """
    content = queue_path.read_text()
    blocks = YAML_BLOCK_RE.findall(content)
    entries = []
    for i, block in enumerate(blocks):
        try:
            entry = yaml.safe_load(block)
        except yaml.YAMLError as e:
            raise RuntimeError(f"Block #{i+1} is not valid YAML: {e}\n---\n{block}\n---")
        if not isinstance(entry, dict):
            raise RuntimeError(f"Block #{i+1} did not parse to a dict: {entry!r}")
        if "cell_id" not in entry:
            raise RuntimeError(f"Block #{i+1} missing cell_id: {entry!r}")
        entries.append(entry)
    return {}, entries


def validate_queue(entries: list[dict]) -> list[str]:
    """Return list of error messages; empty list means valid."""
    errors = []
    for e in entries:
        cell_id = e.get("cell_id", "<unknown>")
        status = e.get("status")
        decision = e.get("decision")
        final = e.get("final_setting")

        if status not in VALID_DECISIONS:
            errors.append(f"{cell_id}: unknown status={status!r}")
            continue

        if decision is None:
            errors.append(f"{cell_id}: decision not filled (status={status})")
            continue

        if decision not in VALID_DECISIONS[status]:
            errors.append(
                f"{cell_id}: decision={decision!r} not valid for status={status} "
                f"(allowed: {sorted(VALID_DECISIONS[status])})"
            )
            continue

        # Required final_setting. Every cell must name a setting; there is no
        # indifferent / unset outcome.
        needs_final = decision in ("override", "seed")
        if decision == "accept" and status == "empty_mbti_projectable":
            # mbti_prediction is the fallback when final_setting is null
            if not final and not e.get("mbti_prediction"):
                errors.append(
                    f"{cell_id}: decision='accept' needs final_setting or mbti_prediction "
                    f"(got final_setting={final!r})"
                )
        elif needs_final and not final:
            errors.append(
                f"{cell_id}: decision={decision!r} requires final_setting (got {final!r})"
            )

        # Value validation: for override/seed, final_setting must be a valid option
        # for this attribute.
        if needs_final and final:
            attr = _attr_from_cell_id(cell_id)
            valid = VALID_SETTINGS.get(attr)
            if valid is None:
                errors.append(f"{cell_id}: unknown attribute {attr!r}")
            elif final not in valid:
                errors.append(
                    f"{cell_id}: final_setting={final!r} is not a valid value for {attr}. "
                    f"Valid options: {valid}"
                )
    return errors


def pick_final_for_entry(entry: dict) -> str:
    """Resolve the final setting for a queue entry (after validation)."""
    decision = entry["decision"]
    status = entry["status"]

    if decision == "accept":
        if status == "non_high":
            return entry["extractor_setting"]
        if status == "empty_mbti_projectable":
            if entry.get("final_setting"):
                return entry["final_setting"]
            return entry["mbti_prediction"]
    # override or seed
    return entry["final_setting"]


def decision_to_source(entry: dict) -> str:
    decision = entry["decision"]
    status = entry["status"]
    if decision == "accept":
        if status == "non_high":
            return "extractor_accepted"
        if status == "empty_mbti_projectable":
            return "mbti_accepted"
    if decision == "override":
        return "hitl_override"
    if decision == "seed":
        return "seed"
    return "unknown"


class MissingDecision(KeyError):
    """A non-High cell has no decision in the HITL queue."""


def resolve_cell(cell_id: str, p2_cell: dict, entry: dict | None) -> dict:
    """Final persona cell for one (context, attribute) pair.

    Pass 2 High confidence auto-accepts; anything else needs a queue decision.
    """
    setting = p2_cell.get("setting")
    conf = p2_cell.get("confidence")

    if setting is not None and conf == "High":
        return {
            "setting": setting,
            "source": "extractor_high",
            "confidence": conf,
            "notes": None,
        }

    if entry is None:
        raise MissingDecision(cell_id)
    source = decision_to_source(entry)
    return {
        "setting": pick_final_for_entry(entry),
        "source": source,
        "confidence": conf if source == "extractor_accepted" else None,
        "notes": entry.get("notes"),
    }


def build_final_matrix(pass2: dict, queue_entries: list[dict]) -> tuple[dict, dict]:
    """Build the final 2 x 14 runtime matrix and stats."""
    # Index queue by cell_id for fast lookup
    by_id = {e["cell_id"]: e for e in queue_entries}

    final = {}
    stats = {}
    missing_decisions = []

    for ctx in CONTEXTS:
        final[ctx] = {}
        for attr in ALL_ATTRIBUTES:
            cell_id = f"{ctx}.{attr}"
            p2_cell = pass2.get(ctx, {}).get(attr) or {}
            try:
                cell_out = resolve_cell(cell_id, p2_cell, by_id.get(cell_id))
            except MissingDecision:
                missing_decisions.append(cell_id)
                continue
            stats[cell_out["source"]] = stats.get(cell_out["source"], 0) + 1

            final[ctx][attr] = cell_out

    if missing_decisions:
        raise RuntimeError(
            f"{len(missing_decisions)} cells not in queue: {missing_decisions[:5]}..."
        )

    return final, stats


def assert_persona_complete(doc: dict, persona_path: Path) -> None:
    """Refuse to write a persona that is not 28 named settings and no `status`."""
    if doc.get("status"):
        raise RuntimeError(f"{persona_path}: `status` key is still set: {doc['status']!r}")
    matrix = doc.get("matrix") or {}
    unnamed = [
        f"{ctx}.{attr}"
        for ctx in CONTEXTS
        for attr in ALL_ATTRIBUTES
        if not str(((matrix.get(ctx) or {}).get(attr) or {}).get("setting") or "").strip()
    ]
    if unnamed:
        raise RuntimeError(
            f"{persona_path}: {len(unnamed)} of {len(CONTEXTS) * len(ALL_ATTRIBUTES)} cells "
            f"name no setting: {unnamed}"
        )


def merge_into_persona(persona_path: Path, pass2: dict, queue_entries: list[dict],
                       pass2_path: Path, queue_path: Path) -> list[tuple[str, str, str]]:
    """Merge a partial Pass 2 (+ its queue) into an existing persona matrix.

    Only the cells the partial Pass 2 holds are replaced; the rest of the file is
    kept as it is, minus the `status` key that marked it unusable.
    Returns [(cell_id, setting, source)] for the replaced cells.
    """
    by_id = {e["cell_id"]: e for e in queue_entries}
    doc = yaml.safe_load(persona_path.read_text())
    if not isinstance(doc, dict) or not isinstance(doc.get("matrix"), dict):
        raise RuntimeError(f"{persona_path} is not a persona matrix YAML")

    merged = []
    missing_decisions = []
    for ctx in CONTEXTS:
        for attr in ALL_ATTRIBUTES:
            p2_cell = (pass2.get(ctx) or {}).get(attr)
            if p2_cell is None:
                continue  # not part of this partial re-extraction
            cell_id = f"{ctx}.{attr}"
            try:
                cell_out = resolve_cell(cell_id, p2_cell, by_id.get(cell_id))
            except MissingDecision:
                missing_decisions.append(cell_id)
                continue
            doc["matrix"].setdefault(ctx, {})[attr] = cell_out
            merged.append((cell_id, cell_out["setting"], cell_out["source"]))

    if missing_decisions:
        raise RuntimeError(
            f"{len(missing_decisions)} re-extracted cells have no decision in the queue: "
            f"{missing_decisions}"
        )

    doc.pop("status", None)
    doc.setdefault("sources", {})
    doc["sources"]["recells_pass2"] = str(pass2_path)
    doc["sources"]["recells_hitl_queue"] = str(queue_path)

    assert_persona_complete(doc, persona_path)

    with open(persona_path, "w") as f:
        yaml.dump(doc, f, sort_keys=False, allow_unicode=True,
                  default_flow_style=False, width=120)
    return merged


def write_persona(final: dict, stats: dict, output_path: Path, character: str,
                  pass2_path: Path, queue_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = {
        "character": character,
        "sources": {
            "pass2": str(pass2_path),
            "hitl_queue": str(queue_path),
        },
        "matrix": final,
    }

    with open(output_path, "w") as f:
        yaml.dump(doc, f, sort_keys=False, allow_unicode=True,
                  default_flow_style=False, width=120)


def main():
    parser = argparse.ArgumentParser(description="Apply HITL decisions to Pass 2 → final persona matrix")
    parser.add_argument("--pass2", type=Path, required=True,
                        help="Pass 2 JSON matrix (same one given to generate_hitl)")
    parser.add_argument("--queue", type=Path, required=True,
                        help="HITL queue YAML (user-reviewed, decision/final_setting filled)")
    parser.add_argument("--character", default=None,
                        help="Persona name for the output YAML (required)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Final persona YAML (default: data/personas/<character>_preferences.yaml)")
    parser.add_argument("--merge-into", type=Path, default=None,
                        help="Merge a PARTIAL Pass 2 (+ its queue) into this existing persona YAML "
                             "in place, instead of rebuilding the whole matrix")
    args = parser.parse_args()

    if args.merge_into is None and args.character is None:
        raise SystemExit("--character is required (e.g. --character 'User B')")
    if args.merge_into is not None and not args.merge_into.exists():
        raise SystemExit(f"Persona file not found: {args.merge_into}")

    if not args.pass2.exists():
        raise SystemExit(f"Pass 2 file not found: {args.pass2}")
    if not args.queue.exists():
        raise SystemExit(f"Queue file not found: {args.queue}")

    with open(args.pass2) as f:
        pass2 = json.load(f)
    _meta, entries = load_queue(args.queue)

    errors = validate_queue(entries)
    if errors:
        print(f"[VALIDATION FAILED] {len(errors)} issue(s):", file=sys.stderr)
        for err in errors[:30]:
            print(f"  - {err}", file=sys.stderr)
        if len(errors) > 30:
            print(f"  ... and {len(errors) - 30} more", file=sys.stderr)
        sys.exit(1)

    if args.merge_into is not None:
        merged = merge_into_persona(
            args.merge_into, pass2, entries, args.pass2, args.queue,
        )
        print(f"[Done] Merged {len(merged)} re-extracted cell(s) into {args.merge_into}")
        for cell_id, setting, source in merged:
            print(f"         {cell_id}: {setting} ({source})")
        return

    final, stats = build_final_matrix(pass2, entries)

    if args.output is None:
        stem = args.character.lower().replace(" ", "_")
        args.output = PROJECT_ROOT / "data" / "personas" / f"{stem}_preferences.yaml"

    write_persona(final, stats, args.output, args.character, args.pass2, args.queue)

    total = sum(stats.values())
    expected = len(CONTEXTS) * len(ALL_ATTRIBUTES)
    print(f"[Done] Final persona matrix: {args.output}")
    print(f"       {total}/{expected} cells written. Source breakdown:")
    for source, count in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"         {source}: {count}")


if __name__ == "__main__":
    main()
