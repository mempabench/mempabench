#!/usr/bin/env python3
"""Render the identity synth file as a Markdown review queue.

Three groups reach the queue, exactly as the plan defines them:
  - the Medium-confidence `life.*` items (the basis of World Design and
    anonymization);
  - all 29 personality_model items (15 facets, 5 dimensions, 8 functions, the
    stack), each shown with its level and the scene_ref + quote pairs it cites;
  - the Medium-confidence behavior items. High ones — life and behavior alike —
    are auto-accepted and never appear here; `apply_identity_decisions.py`
    copies them in verbatim.

The reviewer edits only the ```yaml``` blocks; everything around them is context.
The stack block also shows the MBTI code its order implies — display only, it is
never written to any file.

Usage:
    python3 data/extractor/generate_identity_hitl.py \\
        --synth data/extraction/alex_s01-s03_identity_pass2.json \\
        --character Alex
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

HITL_DIR = Path(__file__).resolve().parents[2] / "data" / "extraction" / "review"

#: `life.*` sections whose item is a yaml mapping instead of a `text` sentence.
LIFE_MAPPING_FIELDS = {
    "life.occupation": ("role", "field", "workplace", "workplace_type"),
    "life.living": ("place", "arrangement"),
    "life.relationship": ("name", "role", "closeness"),
}

DECISION_HINT = "accept | override | drop"
FINAL_TEXT_HINT = (
    "override: text; life items: full mapping; "
    "personality items: level; stack item: ordered list"
)


# ---------------------------------------------------------------------------
# Item collection
# ---------------------------------------------------------------------------

def life_items(synth: dict) -> list[dict]:
    """`life.*` items the confidence gate did not auto-accept."""
    out = []
    for section, items in (synth.get("sections") or {}).items():
        if not section.startswith("life."):
            continue
        for item in items or []:
            if item.get("confidence") != "High":
                out.append({"group": "life", "section": section, "item": item})
    return out


def medium_items(synth: dict) -> list[dict]:
    """Behavior items the confidence gate did not auto-accept."""
    out = []
    for section, items in (synth.get("sections") or {}).items():
        if section.startswith("life."):
            continue
        for item in items or []:
            if item.get("confidence") != "High":
                out.append({"group": "behavior", "section": section, "item": item})
    return out


def high_count(synth: dict) -> int:
    """Auto-accepted items, life and behavior alike."""
    return sum(
        1
        for items in (synth.get("sections") or {}).values()
        for item in items or []
        if item.get("confidence") == "High"
    )


def personality_items(synth: dict) -> list[dict]:
    """The 29 personality_model items: facets, dimensions, functions, stack."""
    model = synth.get("personality_model") or {}
    out: list[dict] = []
    for dimension, block in (model.get("big_five") or {}).items():
        for facet, rating in (block.get("facets") or {}).items():
            out.append({
                "group": "personality",
                "kind": "facet",
                "item_id": f"bigfive.facet.{facet}",
                "dimension": dimension,
                "rating": rating,
                "flags": [],
            })
        out.append({
            "group": "personality",
            "kind": "dimension",
            "item_id": f"bigfive.dimension.{dimension}",
            "dimension": dimension,
            "rating": {"level": block.get("level"), "evidence": []},
            "facets": block.get("facets") or {},
            "flags": block.get("flags") or [],
        })
    jungian = model.get("jungian") or {}
    functions = jungian.get("functions") or {}
    for function, rating in functions.items():
        out.append({
            "group": "personality",
            "kind": "function",
            "item_id": f"jung.{function}",
            "rating": rating,
            "flags": rating.get("flags") or [],
        })
    out.append({
        "group": "personality",
        "kind": "stack",
        "item_id": "jungian_stack",
        "stack": jungian.get("stack") or [],
        "functions": functions,
        "flags": [],
    })
    return out


def mbti_from_stack(stack: list[str]) -> str:
    """The MBTI code this stack implies. Display only, never written to a file.

    The dominant function's attitude gives E/I; the first perceiving and the
    first judging function in the stack give N/S and T/F; whichever of the top
    two is extraverted gives J/P (extraverted judging -> J, perceiving -> P).
    A letter that cannot be derived renders as `?`.
    """
    if not stack:
        return "????"
    attitude = "I" if stack[0].endswith("i") else "E"
    perceiving = next((fn[0] for fn in stack if fn[0] in "NS"), "?")
    judging = next((fn[0] for fn in stack if fn[0] in "TF"), "?")
    extraverted = next((fn for fn in stack[:2] if fn.endswith("e")), None)
    orientation = "?" if extraverted is None else ("J" if extraverted[0] in "TF" else "P")
    return f"{attitude}{perceiving}{judging}{orientation}"


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def _yaml_block(lines: list[str]) -> str:
    return "```yaml\n" + "\n".join(lines) + "\n```"


def _quote(text: str) -> str:
    return "\n".join("> " + line for line in str(text).splitlines())


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items) if items else "_(none)_"


def _decision_block(item_id: str, flags: list[str]) -> str:
    return _yaml_block([
        f"item_id: {item_id}",
        f"flags: {json.dumps(flags)}",
        f"decision: null                # {DECISION_HINT}",
        f"final_text: null              # {FINAL_TEXT_HINT}",
        "notes: null",
    ])


def _cited(evidence: list[Any]) -> list[str]:
    """`scene_ref — "quote"` lines for personality evidence, scene_refs for behavior."""
    lines = []
    for entry in evidence or []:
        if isinstance(entry, dict):
            lines.append(f"{entry.get('scene_ref')} — \"{entry.get('quote')}\"")
        else:
            lines.append(str(entry))
    return lines


def render_life_section(idx: int, entry: dict) -> str:
    section, item = entry["section"], entry["item"]
    fields = LIFE_MAPPING_FIELDS.get(section)
    if fields:
        body = _bullets([f"`{field}`: {item.get(field)}" for field in fields])
        heading = "**Mapping**"
    else:
        body = _quote(item.get("text") or "")
        heading = "**Text**"
    return "\n".join([
        f"## {idx}. `{item['item_id']}` · `{section}`",
        "",
        heading,
        "",
        body,
        "",
        "**Evidence**",
        "",
        _bullets(_cited(item.get("evidence") or [])),
        "",
        _decision_block(item["item_id"], []),
        "",
    ])


def render_personality_section(idx: int, entry: dict) -> str:
    parts = [f"## {idx}. `{entry['item_id']}`", ""]
    if entry["kind"] == "stack":
        stack, functions = entry["stack"], entry["functions"]
        order = " → ".join(
            f"{fn} ({(functions.get(fn) or {}).get('level')})" for fn in stack
        ) or "_(empty)_"
        parts += [
            f"**Stack**: {order}",
            "",
            f"**MBTI reference** (display only, never written to file): `{mbti_from_stack(stack)}`",
            "",
            "**Evidence**",
            "",
            _bullets([
                line
                for fn in stack
                for line in _cited((functions.get(fn) or {}).get("evidence") or [])
            ]),
        ]
    else:
        rating = entry["rating"]
        parts += [f"**Level**: `{rating.get('level')}`", ""]
        if entry["kind"] == "facet":
            parts += [f"**Dimension**: `{entry['dimension']}`", ""]
        if entry["kind"] == "dimension":
            parts += [
                "**Facet levels** (the median of the rated ones is the dimension)",
                "",
                _bullets([
                    f"`{facet}`: {rating_.get('level')}"
                    for facet, rating_ in entry["facets"].items()
                ]),
                "",
            ]
        if entry["kind"] == "function" and rating.get("shows_as"):
            parts += [f"**Shows as**: {rating['shows_as']}", ""]
        evidence = _cited(rating.get("evidence") or [])
        if entry["kind"] == "dimension":
            evidence = _cited([
                item
                for rating_ in entry["facets"].values()
                for item in rating_.get("evidence") or []
            ])
        parts += ["**Evidence**", "", _bullets(evidence)]
    if entry["flags"]:
        parts += ["", f"**Flags**: {', '.join(entry['flags'])}"]
    parts += ["", _decision_block(entry["item_id"], entry["flags"]), ""]
    return "\n".join(parts)


def render_behavior_section(idx: int, entry: dict) -> str:
    section, item = entry["section"], entry["item"]
    return "\n".join([
        f"## {idx}. `{item['item_id']}` · `{section}`",
        "",
        f"**Extractor**: {item.get('confidence')} confidence "
        f"({item.get('n_scenes')} scenes / {item.get('n_episodes')} episodes)",
        "",
        "**Text**",
        "",
        _quote(item.get("text") or ""),
        "",
        "**Evidence**",
        "",
        _bullets(_cited(item.get("evidence") or [])),
        "",
        _decision_block(item["item_id"], []),
        "",
    ])


GROUPS = (
    ("life", "Life", render_life_section),
    ("personality", "Personality model", render_personality_section),
    ("behavior", "Behavior — Medium confidence", render_behavior_section),
)


def render_document(entries: list[dict], character: str, synth_path: Path,
                    auto_accepted: int) -> str:
    counts = {key: sum(1 for e in entries if e["group"] == key) for key, _, _ in GROUPS}
    lines = [
        f"# Identity HITL Review Queue — {character} ({synth_path.stem})",
        "",
        f"**Synth source**: `{synth_path}`",
        "",
        f"**Summary**: {auto_accepted} items auto-accepted (High confidence) · "
        f"**{len(entries)} to review**",
        "",
    ]
    lines += [f"- {title}: {counts[key]}" for key, title, _ in GROUPS]
    lines += [
        "",
        "## How to review",
        "",
        "Edit only the YAML blocks. `decision` is one of `accept`, `override`, `drop`; "
        "leaving it `null` makes the whole run fail.",
        "",
        "| Decision | Meaning | `final_text` |",
        "|---|---|---|",
        "| `accept` | take the item as it stands (a personality item must have a level) | leave null |",
        "| `override` | replace it | required — text, life mapping, level, or the stack list |",
        "| `drop` | leave it out (a personality level stays null) | leave null |",
        "",
        "Then run:",
        "",
        "```",
        "python3 data/extractor/apply_identity_decisions.py \\",
        f"  --synth {synth_path} \\",
        "  --queue <this_file> \\",
        f"  --character '{character}'",
        "```",
        "",
        "---",
        "",
    ]

    idx = 0
    for key, title, renderer in GROUPS:
        group = [e for e in entries if e["group"] == key]
        if not group:
            continue
        lines += [f"# {title} ({len(group)})", ""]
        for entry in group:
            idx += 1
            lines += [renderer(idx, entry), "---", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the identity HITL queue")
    parser.add_argument("--synth", type=Path, required=True, help="identity synth JSON")
    parser.add_argument("--character", default=None, help="default: synth's character")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not args.synth.exists():
        raise SystemExit(f"Synth file not found: {args.synth}")
    synth = json.loads(args.synth.read_text(encoding="utf-8"))
    character = args.character or synth.get("character") or "unknown"

    entries = life_items(synth) + personality_items(synth) + medium_items(synth)

    if args.output is None:
        stem = args.synth.stem.replace("_identity_pass2", "")
        args.output = HITL_DIR / f"{stem}_identity_hitl_queue.md"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        render_document(entries, character, args.synth, high_count(synth)),
        encoding="utf-8",
    )

    print(f"[Done] Identity HITL queue: {args.output}")
    print(f"       {len(entries)} items to review, {high_count(synth)} auto-accepted")
    for key, title, _ in GROUPS:
        print(f"         {title}: {sum(1 for e in entries if e['group'] == key)}")


if __name__ == "__main__":
    main()
