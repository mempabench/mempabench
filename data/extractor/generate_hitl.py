#!/usr/bin/env python3
"""Generate HITL review queue as a Markdown file.

For each of the 28 cells (2 contexts x 14 active attributes):
  - High + filled  → auto-accept via confidence gate (excluded from queue)
  - Non-High filled → section showing extractor evidence + small YAML block
  - Empty, MBTI-projectable → section with MBTI prediction + small YAML block
    (the prediction only for a character with an MBTI table; see MBTI_REFERENCES)
  - Empty, no MBTI (autonomy_level / capability_boundary) → seed prompt + YAML block

The user edits only the YAML code blocks; the surrounding markdown is
context. apply_decisions.py parses all
```yaml``` blocks out of this file.

Usage:
    python data/extractor/generate_hitl.py \\
        --pass2 data/extraction/alex_s01-s03_preference_pass2.json \\
        --character Alex
"""
import argparse
import json
from functools import partial
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
HITL_DIR = Path(__file__).resolve().parents[2] / "data" / "extraction" / "review"

NO_MBTI_ATTRIBUTES = {"autonomy_level", "capability_boundary"}

# Canonical setting options for each attribute — used to show inline hints in the
# generated YAML blocks so reviewers pick valid values (case-sensitive).
# Kept in sync with apply_decisions.py VALID_SETTINGS.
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


def _options_hint(attribute: str) -> str:
    """Return ' | '-joined options for inline YAML comment."""
    opts = VALID_SETTINGS.get(attribute, [])
    return " | ".join(opts)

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


# MBTI projection tables, keyed by character. A character with no entry here has
# no MBTI reference, and the queue shows none (never another character's).
MBTI_REFERENCES = {}


def get_mbti_reference(character: str, attribute: str, context: str):
    """Return dict {prediction, note} for this character's MBTI projection, or None."""
    table = MBTI_REFERENCES.get(character)
    if table is None:
        return None
    return table(attribute, context)


def seed_prompt(attribute: str) -> str:
    if attribute == "autonomy_level":
        return (
            "Autonomy level: Reactive / Self-directed / Autonomous. "
            "How much should the PA act on its own in this context before consulting? "
            "(Extractor found Self-directed High in most other contexts; P-Int Autonomous MH.)"
        )
    if attribute == "capability_boundary":
        return (
            "Capability boundary: `Suggest alternatives` / `Find and hand off`. "
            "When the PA can't do a task itself, should it (a) suggest alternatives for you to try, "
            "or (b) proactively find and hand off to another agent/tool? "
            "(Extractor found 'Find and hand off' High only in P-Ext; other contexts had no signal.)"
        )
    return ""


def matrix_cell_ids(matrix: dict) -> list[str]:
    """The `<context>.<attribute>` cells this Pass 2 file actually covers.

    A partial Pass 2 (a re-extraction of a few cells) holds fewer than the full
    2 x 14 grid; only what it holds is reviewable.
    """
    return [
        f"{ctx}.{attr}"
        for ctx in CONTEXTS
        for attr in ALL_ATTRIBUTES
        if attr in (matrix.get(ctx) or {})
    ]


def classify_cells(matrix: dict) -> list[dict]:
    """Walk the cells this Pass 2 file holds. Skip auto-accept High-confidence cells."""
    out = []
    for ctx in CONTEXTS:
        ctx_cells = matrix.get(ctx, {})
        for attr in ALL_ATTRIBUTES:
            if attr not in ctx_cells:
                continue
            cell = ctx_cells[attr]

            setting = cell.get("setting")
            conf = cell.get("confidence")
            if setting is not None and conf == "High":
                continue

            status = (
                "non_high" if setting is not None else
                "empty_seed_required" if attr in NO_MBTI_ATTRIBUTES else
                "empty_mbti_projectable"
            )
            out.append({
                "cell_id": f"{ctx}.{attr}",
                "context": ctx,
                "attribute": attr,
                "status": status,
                "cell": cell,
            })
    return out


def sort_for_review(entries: list[dict]) -> list[dict]:
    status_order = {
        "empty_seed_required": 0,
        "empty_mbti_projectable": 1,
        "non_high": 2,
    }
    return sorted(entries, key=lambda e: (status_order[e["status"]], e["context"], e["attribute"]))


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def _yaml_block(lines: list[str]) -> str:
    return "```yaml\n" + "\n".join(lines) + "\n```"


def _quote(text: str) -> str:
    return "\n".join("> " + line for line in text.splitlines())


def _bullet_quotes(items: list[str]) -> str:
    if not items:
        return "_(none)_"
    return "\n".join(f"- {item}" for item in items)


def render_seed_section(idx: int, entry: dict) -> str:
    ctx, attr = entry["context"], entry["attribute"]
    prompt = seed_prompt(attr)
    yaml_body = [
        f"cell_id: {ctx}.{attr}",
        "status: empty_seed_required",
        "decision: null         # seed",
        f"final_setting: null    # {_options_hint(attr)}",
        "notes: null",
    ]
    return (
        f"## {idx}. `{ctx}` · `{attr}`\n\n"
        f"**Seed prompt**\n\n"
        f"{_quote(prompt)}\n\n"
        f"{_yaml_block(yaml_body)}\n"
    )


def render_mbti_empty_section(idx: int, entry: dict, character: str) -> str:
    ctx, attr = entry["context"], entry["attribute"]
    ref = get_mbti_reference(character, attr, ctx)
    yaml_body = [
        f"cell_id: {ctx}.{attr}",
        "status: empty_mbti_projectable",
        f"mbti_prediction: {ref['prediction'] if ref else 'null'}",
        "decision: null         # accept | override",
        f"final_setting: null    # on override: {_options_hint(attr)}",
        "notes: null",
    ]
    head = f"## {idx}. `{ctx}` · `{attr}`\n\n"
    if ref:
        head += f"**MBTI prediction**: `{ref['prediction']}`\n\n{_quote(ref['note'])}\n\n"
    return head + f"{_yaml_block(yaml_body)}\n"


def render_non_high_section(idx: int, entry: dict, character: str) -> str:
    ctx, attr = entry["context"], entry["attribute"]
    cell = entry["cell"]
    ex_setting = cell.get("setting")
    ex_conf = cell.get("confidence")
    ex_summary = cell.get("evidence_summary") or ""
    prod = cell.get("production_evidence") or []
    recp = cell.get("reception_evidence") or []
    asym = cell.get("asymmetry")
    ref = get_mbti_reference(character, attr, ctx)

    parts = [
        f"## {idx}. `{ctx}` · `{attr}`",
        "",
        f"**Extractor**: `{ex_setting}` (confidence: {ex_conf})",
        "",
        "**Evidence summary**",
        "",
        _quote(ex_summary) if ex_summary else "_(none)_",
        "",
        "**Production evidence**",
        "",
        _bullet_quotes(prod),
        "",
        "**Reception evidence**",
        "",
        _bullet_quotes(recp),
    ]
    if asym:
        parts += ["", f"**Asymmetry**: {asym}"]
    if ref:
        parts += ["", f"**MBTI reference**: `{ref['prediction']}` — {ref['note']}"]
    yaml_body = [
        f"cell_id: {ctx}.{attr}",
        "status: non_high",
        f"extractor_setting: {ex_setting}",
        f"mbti_prediction: {ref['prediction'] if ref else 'null'}",
        "decision: null         # accept (use extractor_setting) | override",
        f"final_setting: null    # on override: {_options_hint(attr)}",
        "notes: null",
    ]
    parts += ["", _yaml_block(yaml_body), ""]
    return "\n".join(parts)


def render_document(entries: list[dict], character: str, pass2_path: Path,
                    counts: dict, total_cells: int) -> str:
    lines = [
        f"# HITL Review Queue — {character} ({pass2_path.stem})",
        "",
        f"**Pass 2 source**: `{pass2_path}`",
        "",
        f"**Summary**: {total_cells} cells · "
        f"{total_cells - len(entries)} auto-accepted (High confidence) · "
        f"**{len(entries)} to review**",
        "",
        f"- `empty_seed_required`: {counts.get('empty_seed_required', 0)}",
        f"- `empty_mbti_projectable`: {counts.get('empty_mbti_projectable', 0)}",
        f"- `non_high`: {counts.get('non_high', 0)}",
        "",
        "## How to review",
        "",
        "For each cell below, edit the YAML code block to fill `decision`, "
        "`final_setting`, and optionally `notes`.",
        "",
        "| Status | Valid `decision` | `final_setting` |",
        "|---|---|---|",
        "| `non_high` | `accept` / `override` | required if `override` |",
        "| `empty_mbti_projectable` | `accept` / `override` | optional on accept (uses `mbti_prediction`); required on override |",
        "| `empty_seed_required` | `seed` | required |",
        "",
        "Every cell must end up with one of the named settings for its attribute — there is no "
        "indifferent / unset outcome. If the evidence is weak, pick the best-supported setting "
        "and say why in `notes`.",
        "",
        "Then run:",
        "",
        "```",
        f"python data/extractor/apply_decisions.py \\",
        f"  --pass2 {pass2_path} \\",
        "  --queue <this_file>",
        "```",
        "",
    ]

    if total_cells != len(ALL_ATTRIBUTES) * len(CONTEXTS):
        lines += [
            "_Partial Pass 2 — add `--merge-into <persona yaml>` to the command above so these "
            "cells are merged into the existing persona instead of rebuilding the whole matrix._",
            "",
        ]

    lines += [
        "---",
        "",
    ]

    # Group entries by status for section headers
    groups = {}
    for e in entries:
        groups.setdefault(e["status"], []).append(e)

    section_titles = {
        "empty_seed_required": "Seed required",
        "empty_mbti_projectable": "Empty — MBTI projectable",
        "non_high": "Non-High confidence",
    }

    idx = 0
    for status in ("empty_seed_required", "empty_mbti_projectable", "non_high"):
        if status not in groups:
            continue
        group = groups[status]
        lines.append(f"# {section_titles[status]} ({len(group)})")
        lines.append("")
        renderer = {
            "empty_seed_required": render_seed_section,
            "empty_mbti_projectable": partial(render_mbti_empty_section, character=character),
            "non_high": partial(render_non_high_section, character=character),
        }[status]
        for e in group:
            idx += 1
            lines.append(renderer(idx, e))
            lines.append("---")
            lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate HITL review queue (markdown) from Pass 2 matrix")
    parser.add_argument("--pass2", type=Path, required=True)
    parser.add_argument("--character", required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not args.pass2.exists():
        raise SystemExit(f"Pass 2 file not found: {args.pass2}")

    with open(args.pass2) as f:
        matrix = json.load(f)

    entries = sort_for_review(classify_cells(matrix))
    counts = {}
    for e in entries:
        counts[e["status"]] = counts.get(e["status"], 0) + 1

    cell_ids = matrix_cell_ids(matrix)
    total_cells = len(cell_ids)
    full_grid = len(ALL_ATTRIBUTES) * len(CONTEXTS)
    if total_cells != full_grid:
        print(f"[Partial] This Pass 2 file holds {total_cells}/{full_grid} cells: "
              f"{', '.join(cell_ids)}")

    if args.output is None:
        stem = args.pass2.stem.replace("_preference_pass2", "")
        args.output = HITL_DIR / f"{stem}_preference_hitl_queue.md"
    args.output.parent.mkdir(parents=True, exist_ok=True)

    doc = render_document(entries, args.character, args.pass2, counts, total_cells)
    args.output.write_text(doc)

    print(f"[Done] HITL queue (markdown): {args.output}")
    print(f"       {len(entries)} cells to review (auto-accepted {total_cells - len(entries)} High-conf cells)")
    for status, count in counts.items():
        print(f"         {status}: {count}")


if __name__ == "__main__":
    main()
