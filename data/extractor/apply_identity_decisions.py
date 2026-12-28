#!/usr/bin/env python3
"""Merge the identity HITL decisions with the synth file → named identity yaml (plan step 3).

High-confidence items — `life.*` and behavior alike — are copied in verbatim;
everything the queue holds (the Medium `life.*` items, the 29 personality_model
items, the Medium behavior items) enters only through its decision. A single
`decision: null` fails the whole run.

Facet decisions are reviewed but do not reach the file: identity v2 records the
five Big Five dimensions, and each dimension is its own queue item.

`render_background(life)` lives here because step 4 re-renders the background from
the anonymized `life` and `scripts/check_anonymization.py` compares the two. It is
pure: it reads nothing but the mapping it is handed.

Usage:
    python3 data/extractor/apply_identity_decisions.py \\
        --synth data/extraction/alex_s01-s03_identity_pass2.json \\
        --queue "/path/to/alex_s01-s03_identity_hitl_queue.md" \\
        --character "Alex Example" --source "Example Show"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

#: `life.*` sections whose item is a mapping instead of a `text` sentence.
LIFE_MAPPING_FIELDS = {
    "life.occupation": ("role", "field", "workplace", "workplace_type"),
    "life.living": ("place", "arrangement"),
    "life.relationship": ("name", "role", "closeness"),
}

REACTION_TO_OTHERS = (
    "gets_it_wrong", "gets_it_right", "questions_them", "acts_without_asking",
)
REACTION_TO_EVENTS = (
    "plan_disrupted", "bad_outcome", "demand_from_others",
    "conflict_with_third_party", "own_error_exposed",
)

#: Behavior section -> dotted path in the identity document.
TEXT_TARGETS = {
    "life.routine": "life.routines",
    "life.hobby": "life.hobbies",
    "personality_trait": "personality_traits",
    "trigger.irritated_by": "triggers.irritated_by",
    "trigger.pleased_by": "triggers.pleased_by",
    "speech.tone": "speech_style.tone",
    "speech.vocabulary": "speech_style.vocabulary_level",
    "speech.sentence_pattern": "speech_style.sentence_patterns",
    "speech.catchphrase": "speech_style.catchphrases",
    "speech.quirk": "speech_style.quirks",
    "register.close": "register_by_audience.close",
    "register.colleague": "register_by_audience.colleague",
    "register.institution": "register_by_audience.institution",
    "register.stranger_or_service": "register_by_audience.stranger_or_service",
    "act": "act_repertoire",
    "knowledge.expert_in": "knowledge_bounds.expert_in",
    "knowledge.weak_in": "knowledge_bounds.weak_in",
}
TEXT_TARGETS.update({
    f"reaction.to_others.{key}": f"reaction.to_others.{key}"
    for key in REACTION_TO_OTHERS
})
TEXT_TARGETS.update({
    f"reaction.to_events.{key}": f"reaction.to_events.{key}"
    for key in REACTION_TO_EVENTS
})

#: Targets holding one string; several accepted items are joined with "; ".
SINGLE_STRING_TARGETS = {
    "speech_style.tone",
    "speech_style.vocabulary_level",
    *(f"register_by_audience.{key}"
      for key in ("close", "colleague", "institution", "stranger_or_service")),
    *(f"reaction.to_others.{key}" for key in REACTION_TO_OTHERS),
    *(f"reaction.to_events.{key}" for key in REACTION_TO_EVENTS),
}

VALID_DECISIONS = ("accept", "override", "drop")
YAML_BLOCK_RE = re.compile(r"```yaml\s*\n(.*?)\n```", re.DOTALL)


# ---------------------------------------------------------------------------
# Background rendering (reused by anonymize.py and check_anonymization.py)
# ---------------------------------------------------------------------------

def _closest(relationships: list[Any]) -> list[str]:
    """The closest one or two people, rendered as `Name (role)`.

    "Closest" is whatever the `closeness` field calls close; with nothing
    marked, the first relationship stands in.
    """
    people = [r for r in relationships if isinstance(r, dict) and r.get("name")]
    close = [r for r in people if "clos" in str(r.get("closeness") or "").lower()]
    chosen = (close or people)[:2]
    return [
        f"{r['name']} ({r['role']})" if r.get("role") else str(r["name"])
        for r in chosen
    ]


def _sentence(clause: str) -> str:
    return clause[0].upper() + clause[1:] + "."


def render_background(life: dict) -> str:
    """One or two sentences from `life`: what this person does, where, with whom.

    Pure and deterministic — the anonymized file re-renders it from the
    anonymized `life`, and step 5a asserts the two are equal.
    """
    life = life or {}
    occupation = life.get("occupation") or {}
    living = life.get("living") or {}
    sentences = []

    # The role already names the field in almost every case ("marine
    # biologist"), so the field only stands in when there is no role.
    subject = str(occupation.get("role") or occupation.get("field") or "").strip()
    workplace = str(occupation.get("workplace") or "").strip()
    if subject:
        sentences.append(_sentence(f"{subject} at {workplace}" if workplace else subject))

    place = str(living.get("place") or "").strip()
    arrangement = str(living.get("arrangement") or "").strip()
    # Closeness is not cohabitation, so the closest people get their own
    # sentence instead of a "lives with" clause.
    if place:
        sentences.append(_sentence(f"Lives in {place}"))
    if arrangement:
        sentences.append(_sentence(arrangement))
    companions = _closest(life.get("relationships") or [])
    if companions:
        sentences.append(_sentence("Closest to " + " and ".join(companions)))

    return " ".join(sentences)


# ---------------------------------------------------------------------------
# Queue loading and validation
# ---------------------------------------------------------------------------

def load_queue(queue_path: Path) -> list[dict]:
    """Every ```yaml``` block in the reviewed markdown, in document order."""
    entries = []
    for number, block in enumerate(YAML_BLOCK_RE.findall(queue_path.read_text(encoding="utf-8")), 1):
        try:
            entry = yaml.safe_load(block)
        except yaml.YAMLError as exc:
            raise RuntimeError(f"Block #{number} is not valid YAML: {exc}\n---\n{block}\n---")
        if not isinstance(entry, dict) or "item_id" not in entry:
            raise RuntimeError(f"Block #{number} is not a decision block: {entry!r}")
        entries.append(entry)
    return entries


def personality_values(synth: dict) -> dict[str, Any]:
    """item_id -> the value a personality item carries (a level, or the stack)."""
    model = synth.get("personality_model") or {}
    values: dict[str, Any] = {}
    for dimension, block in (model.get("big_five") or {}).items():
        for facet, rating in (block.get("facets") or {}).items():
            values[f"bigfive.facet.{facet}"] = rating.get("level")
        values[f"bigfive.dimension.{dimension}"] = block.get("level")
    jungian = model.get("jungian") or {}
    for function, rating in (jungian.get("functions") or {}).items():
        values[f"jung.{function}"] = rating.get("level")
    values["jungian_stack"] = jungian.get("stack") or []
    return values


def behavior_item_ids(synth: dict) -> set[str]:
    return {
        item["item_id"]
        for items in (synth.get("sections") or {}).values()
        for item in items or []
    }


def validate_queue(entries: list[dict], synth: dict) -> list[str]:
    """Every reason this queue cannot be applied, in queue order."""
    known_behavior = behavior_item_ids(synth)
    personality = personality_values(synth)
    errors = []
    for entry in entries:
        item_id = entry.get("item_id")
        decision = entry.get("decision")
        final = entry.get("final_text")

        if item_id not in known_behavior and item_id not in personality:
            errors.append(f"{item_id}: not an item of the synth file")
            continue
        if decision is None:
            errors.append(f"{item_id}: decision not filled")
            continue
        if decision not in VALID_DECISIONS:
            errors.append(
                f"{item_id}: decision={decision!r} is not one of {list(VALID_DECISIONS)}"
            )
            continue
        if decision == "override" and final in (None, "", [], {}):
            errors.append(f"{item_id}: decision='override' requires final_text")
        if decision == "accept" and item_id in personality and not personality[item_id]:
            errors.append(
                f"{item_id}: decision='accept' needs a level; the rater left it null "
                "— fill final_text with a level and override, or drop it"
            )
    return errors


def _decided(entry: dict, stored: Any) -> Any:
    """The value a decision resolves to: accept keeps it, override replaces it."""
    if entry["decision"] == "accept":
        return stored
    if entry["decision"] == "override":
        return entry["final_text"]
    return None


# ---------------------------------------------------------------------------
# Document assembly
# ---------------------------------------------------------------------------

def _skeleton() -> dict:
    return {
        "life": {
            "occupation": {}, "living": {},
            "relationships": [], "routines": [], "hobbies": [],
        },
        "personality_traits": [],
        "triggers": {"irritated_by": [], "pleased_by": []},
        "personality_model": {"big_five": {}, "jungian_stack": []},
        "speech_style": {
            "tone": None,
            "sentence_patterns": [], "catchphrases": [], "quirks": [],
        },
        "register_by_audience": {
            "close": None, "colleague": None, "institution": None,
            "stranger_or_service": None,
        },
        "reaction": {
            "to_others": {key: None for key in REACTION_TO_OTHERS},
            "to_events": {key: None for key in REACTION_TO_EVENTS},
        },
        "act_repertoire": [],
        "knowledge_bounds": {"expert_in": [], "weak_in": []},
    }


def _set(document: dict, path: str, value: Any) -> None:
    keys = path.split(".")
    node = document
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value


def build_life_and_texts(synth: dict, decisions: dict[str, dict]) -> tuple[dict, dict]:
    """Walk the synth sections once: mapping items into `life`, the rest into texts."""
    document = _skeleton()
    texts: dict[str, list[str]] = {}
    mappings: dict[str, list[dict]] = {section: [] for section in LIFE_MAPPING_FIELDS}

    for section, items in (synth.get("sections") or {}).items():
        for item in items or []:
            queued = decisions.get(item["item_id"])
            if queued is not None:
                value = _decided(queued, item)
                if value is None:
                    continue
            elif item.get("confidence") != "High":
                raise RuntimeError(f"{item['item_id']}: needs review but is not in the queue")
            else:
                value = item

            if section in LIFE_MAPPING_FIELDS:
                fields = LIFE_MAPPING_FIELDS[section]
                mappings[section].append({key: value.get(key) for key in fields})
            elif section in TEXT_TARGETS:
                text = value["text"] if isinstance(value, dict) else value
                texts.setdefault(TEXT_TARGETS[section], []).append(text)

    for section, target in (("life.occupation", "occupation"), ("life.living", "living")):
        if len(mappings[section]) > 1:
            raise RuntimeError(
                f"{section}: {len(mappings[section])} items kept, expected at most one "
                "— drop or override the others"
            )
        if mappings[section]:
            document["life"][target] = mappings[section][0]
    document["life"]["relationships"] = mappings["life.relationship"]

    for target, values in texts.items():
        _set(document, target,
             "; ".join(values) if target in SINGLE_STRING_TARGETS else values)
    return document, texts


def build_personality_model(synth: dict, decisions: dict[str, dict]) -> dict:
    """Dimension levels with their facets' scene_refs, and the top-four stack."""
    model = synth.get("personality_model") or {}
    big_five = {}
    for dimension, block in (model.get("big_five") or {}).items():
        queued = decisions.get(f"bigfive.dimension.{dimension}")
        level = _decided(queued, block.get("level")) if queued else block.get("level")
        scene_refs: dict[str, None] = {}
        for rating in (block.get("facets") or {}).values():
            if rating.get("level") is None:
                continue
            for cited in rating.get("evidence") or []:
                scene_refs.setdefault(cited.get("scene_ref"), None)
        big_five[dimension] = {"level": level, "evidence": list(scene_refs)}

    jungian = model.get("jungian") or {}
    functions = jungian.get("functions") or {}
    stack_entry = decisions.get("jungian_stack")
    stack = _decided(stack_entry, jungian.get("stack") or []) if stack_entry else jungian.get("stack") or []

    stack_out = []
    for function in (stack or [])[:4]:
        rating = functions.get(function) or {}
        queued = decisions.get(f"jung.{function}")
        level = _decided(queued, rating.get("level")) if queued else rating.get("level")
        stack_out.append({
            "fn": function,
            "level": level,
            "shows_as": rating.get("shows_as"),
        })
    return {"big_five": big_five, "jungian_stack": stack_out}


def build_identity(synth: dict, entries: list[dict], *, character: str, source: str | None,
                   synth_path: Path, queue_path: Path) -> dict:
    decisions = {entry["item_id"]: entry for entry in entries}
    document, _ = build_life_and_texts(synth, decisions)
    document["personality_model"] = build_personality_model(synth, decisions)
    life = document["life"]
    return {
        "name": character,
        "source": source,
        "sources": {"synth": str(synth_path), "hitl_queue": str(queue_path)},
        "life": life,
        "personality_traits": document["personality_traits"],
        "triggers": document["triggers"],
        "personality_model": document["personality_model"],
        "speech_style": document["speech_style"],
        "register_by_audience": document["register_by_audience"],
        "reaction": document["reaction"],
        "act_repertoire": document["act_repertoire"],
        "knowledge_bounds": document["knowledge_bounds"],
        "sim_rules": [],
        "background": render_background(life),
    }


def write_identity(identity: dict, output_path: Path, queue_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# {identity['name']} — persona identity (v2), written by "
        "data/extractor/apply_identity_decisions.py\n"
        f"# Decisions: {queue_path}\n"
        "# Regenerate from the synth file and the queue; do not hand-edit.\n\n"
    )
    output_path.write_text(
        header + yaml.safe_dump(identity, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply identity HITL decisions → identity yaml")
    parser.add_argument("--synth", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--character", required=True, help="name written into the file")
    parser.add_argument("--source", default=None, help="source work, e.g. 'Example Show'")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    for path in (args.synth, args.queue):
        if not path.exists():
            raise SystemExit(f"File not found: {path}")

    synth = json.loads(args.synth.read_text(encoding="utf-8"))
    entries = load_queue(args.queue)

    errors = validate_queue(entries, synth)
    if errors:
        print(f"[VALIDATION FAILED] {len(errors)} issue(s):", file=sys.stderr)
        for error in errors[:30]:
            print(f"  - {error}", file=sys.stderr)
        if len(errors) > 30:
            print(f"  ... and {len(errors) - 30} more", file=sys.stderr)
        raise SystemExit(1)

    identity = build_identity(
        synth, entries,
        character=args.character, source=args.source,
        synth_path=args.synth, queue_path=args.queue,
    )
    output = args.output or (
        Path(__file__).resolve().parents[2] / "data" / "personas"
        / f"{args.character.lower().replace(' ', '_')}_identity.yaml"
    )
    write_identity(identity, output, args.queue)

    print(f"[Done] Identity: {output}")
    print(f"       {len(entries)} decisions applied, background: {identity['background']}")


if __name__ == "__main__":
    main()
