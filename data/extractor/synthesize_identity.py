#!/usr/bin/env python3
"""Consolidate per-scene identity observations into one synth file (plan step 2).

One LLM call per section group (`SECTION_GROUPS`), so each call sees only its own
observations and its own caps and merging stays tractable. The input is every
behavior-label observation of
`data/extraction/<char>_<seasons>_identity_pass1.jsonl`, grouped by section; the
`bigfive.*` / `jung.*` observations belong to `rate_personality_model.py` and are
not sent here. A single section with more than `SPLIT_THRESHOLD` observations is
synthesized in halves, then one extra call merges the two halves' items.

The script, not the model, enforces the evidence rules: an item survives only if
at least one of its `evidence` scene_refs appears in the input, and its `text`
repeats no quote and no name from the observations (`speech.catchphrase` is the
exception — there the text is the line itself). Surviving items get `item_id`,
`n_scenes`, `n_episodes` and `confidence` (High at >= 3 scenes across >= 2
episodes, Medium otherwise); High items are auto-accepted, Medium ones go to
human review.

Usage:
    python3 -m data.extractor.synthesize_identity --character Alex --seasons 1-3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from data.extractor.extract import (  # noqa: E402
    DEFAULT_PASS2_MODEL,
    IDENTITY_BEHAVIOR_SECTIONS,
    OUTPUT_DIR,
    OpenRouterClient,
    _format_call_cost,
    _load_prompt,
    parse_seasons,
)

#: `life.*` sections whose items are a yaml mapping, not a `text` sentence.
LIFE_MAPPING_FIELDS = {
    "life.occupation": ("role", "field", "workplace", "workplace_type"),
    "life.living": ("place", "arrangement"),
    "life.relationship": ("name", "role", "closeness"),
}

#: One model call per group. Sending all sections at once made the model emit
#: roughly one item per observation instead of merging.
SECTION_GROUPS = (
    ("life", ("life.occupation", "life.living", "life.relationship",
              "life.routine", "life.hobby")),
    ("personality", ("personality_trait", "trigger.irritated_by",
                     "trigger.pleased_by")),
    ("speech", ("speech.tone", "speech.vocabulary", "speech.sentence_pattern",
                "speech.catchphrase", "speech.quirk")),
    ("register", ("register.close", "register.colleague", "register.institution",
                  "register.stranger_or_service")),
    ("reaction.to_others", ("reaction.to_others.gets_it_wrong",
                            "reaction.to_others.gets_it_right",
                            "reaction.to_others.questions_them",
                            "reaction.to_others.acts_without_asking")),
    ("reaction.to_events", ("reaction.to_events.plan_disrupted",
                            "reaction.to_events.bad_outcome",
                            "reaction.to_events.demand_from_others",
                            "reaction.to_events.conflict_with_third_party",
                            "reaction.to_events.own_error_exposed")),
    ("act", ("act",)),
    ("knowledge", ("knowledge.expert_in", "knowledge.weak_in")),
)

#: The system prompt's caps, repeated per call for the sections it covers.
SECTION_CAPS = {
    "life.occupation": "exactly 1 item",
    "life.living": "exactly 1 item",
    "life.relationship": "no cap, one item per person",
    "life.routine": "at most 6 items",
    "life.hobby": "at most 6 items",
    "personality_trait": "at most 8 items",
    "trigger.irritated_by": "at most 6 items",
    "trigger.pleased_by": "at most 6 items",
    "speech.tone": "no cap",
    "speech.vocabulary": "no cap",
    "speech.sentence_pattern": "at most 6 items",
    "speech.catchphrase": "at most 5 items, the verbatim line is the text",
    "speech.quirk": "at most 6 items",
    "register.close": "at most 1 item",
    "register.colleague": "at most 1 item",
    "register.institution": "at most 1 item",
    "register.stranger_or_service": "at most 1 item",
    "reaction.to_others.gets_it_wrong": "at most 1 item",
    "reaction.to_others.gets_it_right": "at most 1 item",
    "reaction.to_others.questions_them": "at most 1 item",
    "reaction.to_others.acts_without_asking": "at most 1 item",
    "reaction.to_events.plan_disrupted": "at most 1 item",
    "reaction.to_events.bad_outcome": "at most 1 item",
    "reaction.to_events.demand_from_others": "at most 1 item",
    "reaction.to_events.conflict_with_third_party": "at most 1 item",
    "reaction.to_events.own_error_exposed": "at most 1 item",
    "act": "at most 10 items",
    "knowledge.expert_in": "at most 6 items",
    "knowledge.weak_in": "at most 6 items",
}

#: A single section with more observations than this is synthesized in two
#: halves plus one merge call.
SPLIT_THRESHOLD = 250

#: The merge call: two halves' items in, one merged list out.
MERGE_USER_TEMPLATE = """\
Target character: {character}
Section: {section}
Cap for this section: {cap}

Two earlier calls each consolidated one half of this section's observations. \
Their items are below, with the scene_refs that support them.

## Items from the first half

{first_half}

## Items from the second half

{second_half}

Merge the two lists into one list for `{section}`. Two items an actor would play \
the same way are one item: keep one text and take the union of their `evidence` \
scene_refs. Keep every scene_ref of every item you merge, and never invent one. \
Respect the cap above; when more items remain than the cap allows, keep the ones \
supported by the most distinct scenes.

JSON only:
```json
{{"items": [{{"text": "...", "evidence": ["S01E01 Scene 1"]}}]}}
```
"""

# extract.py's client timeout (120s) is sized for one scene; a synthesis call
# carries one group's observations, so the operator can raise it.
DEFAULT_TIMEOUT_SECONDS = 120.0
SYNTH_MAX_TOKENS = 48000


def season_slug(seasons: list[int]) -> str:
    """Compact season slug, matching extract.py's output file naming."""
    if len(seasons) == 1:
        return f"s{seasons[0]:02d}"
    if seasons == list(range(seasons[0], seasons[-1] + 1)):
        return f"s{seasons[0]:02d}-s{seasons[-1]:02d}"
    return f"s{'_'.join(f'{season:02d}' for season in seasons)}"


def parse_json_response(raw_response: str) -> dict:
    """Parse a model response that may be wrapped in a markdown code fence."""
    response_json = raw_response.strip()
    if response_json.startswith("```"):
        response_json = response_json.split("\n", 1)[1]
        response_json = response_json.rsplit("```", 1)[0]
    return json.loads(response_json)


def call_model(
    client: Any,
    model: str,
    system: str,
    user: str,
    label: str,
    max_tokens: int = SYNTH_MAX_TOKENS,
) -> str:
    """One chat call with the per-call tokens / seconds / cost log line."""
    call_start = time.monotonic()
    raw_response = client.chat(
        model=model,
        system=system,
        user=user,
        max_tokens=max_tokens,
        include_usage=True,
    )
    usage = getattr(client, "last_usage", {}) or {}
    print(
        f"  [{label}] {_format_call_cost(usage, time.monotonic() - call_start)}",
        flush=True,
    )
    return raw_response


def load_observations(path: Path) -> tuple[list[dict], dict[str, int]]:
    """Read the per-scene observation JSONL.

    Skips `relevant: false` scenes, observations without a quote (the plan's hard
    evidence rule), and observations marked `confirmed_by_scene: false` — someone
    else describing the target counts only when the target's own behavior in that
    scene confirms it. All three are counted. Every returned observation carries
    the scene_ref of its line.
    """
    observations: list[dict] = []
    stats = {
        "scenes": 0,
        "skipped_scenes": 0,
        "dropped_no_quote": 0,
        "dropped_unconfirmed": 0,
    }
    with open(path) as obs_file:
        for line in obs_file:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not record.get("relevant"):
                stats["skipped_scenes"] += 1
                continue
            stats["scenes"] += 1
            for observation in record.get("observations") or []:
                quote = (observation.get("quote") or "").strip()
                if not quote:
                    stats["dropped_no_quote"] += 1
                    continue
                if observation.get("confirmed_by_scene") is False:
                    stats["dropped_unconfirmed"] += 1
                    continue
                observations.append(
                    {
                        **observation,
                        "quote": quote,
                        "scene_ref": record["scene_ref"],
                    }
                )
    return observations, stats


def behavior_observations(observations: list[dict]) -> list[dict]:
    """The 29 behavior-label observations (bigfive.* / jung.* go to the rater)."""
    behavior_sections = set(IDENTITY_BEHAVIOR_SECTIONS)
    return [
        observation
        for observation in observations
        if observation.get("section") in behavior_sections
    ]


def format_observations_by_section(observations: list[dict]) -> str:
    """Group the observations under their section headers for the prompt."""
    blocks = []
    for section in IDENTITY_BEHAVIOR_SECTIONS:
        section_observations = [
            observation
            for observation in observations
            if observation["section"] == section
        ]
        if not section_observations:
            continue
        blocks.append(f"### {section} ({len(section_observations)})")
        for observation in section_observations:
            name = observation.get("name")
            name_text = f" [name: {name}]" if name else ""
            blocks.append(
                f"- {observation['scene_ref']}{name_text}: "
                f"{observation.get('note') or ''} — \"{observation['quote']}\""
            )
        blocks.append("")
    return "\n".join(blocks).strip()


def format_section_caps(sections: list[str]) -> str:
    """The sections one call covers, each with its cap."""
    return "\n".join(f"- `{section}`: {SECTION_CAPS[section]}" for section in sections)


def validate_sections(
    raw_sections: dict,
    observations: list[dict],
) -> tuple[dict[str, list[dict]], dict[str, int]]:
    """Apply the evidence and no-verbatim rules to the model's items.

    Drops items whose `evidence` holds no scene_ref from the input, and items
    whose `text` repeats an observed quote or name (`speech.catchphrase` keeps
    its line). Survivors get `item_id`, `n_scenes`, `n_episodes`, `confidence`
    — `life.*` items included, so a well-evidenced life fact is auto-accepted
    like a behavior item.
    """
    scene_refs = {observation["scene_ref"] for observation in observations}
    quotes = {observation["quote"] for observation in observations}
    names = {
        observation["name"].strip()
        for observation in observations
        if (observation.get("name") or "").strip()
    }
    counts = {
        "dropped_no_evidence": 0,
        "dropped_verbatim_text": 0,
        "dropped_no_text": 0,
        "dropped_unknown_section": 0,
    }
    sections: dict[str, list[dict]] = {
        section: [] for section in IDENTITY_BEHAVIOR_SECTIONS
    }

    for section, items in (raw_sections or {}).items():
        if section not in sections:
            counts["dropped_unknown_section"] += len(items or [])
            continue
        for item in items or []:
            evidence = [
                scene_ref
                for scene_ref in item.get("evidence") or []
                if scene_ref in scene_refs
            ]
            if not evidence:
                counts["dropped_no_evidence"] += 1
                continue

            kept: dict[str, Any] = {
                "item_id": f"{section}.{len(sections[section]) + 1:03d}"
            }
            if section in LIFE_MAPPING_FIELDS:
                for field in LIFE_MAPPING_FIELDS[section]:
                    kept[field] = item.get(field)
            else:
                text = item.get("text")
                if not isinstance(text, str) or not text.strip():
                    counts["dropped_no_text"] += 1
                    continue
                if section != "speech.catchphrase" and (
                    any(quote in text for quote in quotes)
                    or any(name in text for name in names)
                ):
                    counts["dropped_verbatim_text"] += 1
                    continue
                kept["text"] = text

            episodes = {scene_ref.split(" ", 1)[0] for scene_ref in evidence}
            n_scenes = len(set(evidence))
            kept["evidence"] = evidence
            kept["n_scenes"] = n_scenes
            kept["n_episodes"] = len(episodes)
            kept["confidence"] = (
                "High" if n_scenes >= 3 and len(episodes) >= 2 else "Medium"
            )
            sections[section].append(kept)

    return sections, counts


def count_stats(sections: dict[str, list[dict]]) -> dict[str, int]:
    """High auto-accepts, Medium goes to review — `life.*` items included."""
    high = 0
    needs_review = 0
    for items in sections.values():
        for item in items:
            if item.get("confidence") == "High":
                high += 1
            else:
                needs_review += 1
    return {"high": high, "needs_review": needs_review}


def synthesize(
    client: Any,
    model: str,
    character: str,
    seasons: list[int],
    observations: list[dict],
    scene_count: int,
    prompts: dict[str, str],
    split_threshold: int = SPLIT_THRESHOLD,
) -> tuple[dict, dict[str, int]]:
    """One call per section group, then post-validation over the whole result.

    A section with more than `split_threshold` observations is synthesized in two
    halves followed by one merge call. Returns (synth document, drop counts).
    """
    by_section: dict[str, list[dict]] = {}
    for observation in observations:
        by_section.setdefault(observation["section"], []).append(observation)

    totals = {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost": 0.0,
        "seconds": 0.0,
    }

    def run_call(label: str, user_message: str) -> dict:
        """One call, parsed. A malformed JSON body is retried once."""
        error: Exception | None = None
        for suffix in ("", " retry"):
            call_start = time.monotonic()
            raw_response = call_model(
                client, model, prompts["identity_synth_system"],
                user_message, label + suffix,
            )
            usage = getattr(client, "last_usage", {}) or {}
            totals["calls"] += 1
            totals["prompt_tokens"] += usage.get("prompt_tokens") or 0
            totals["completion_tokens"] += usage.get("completion_tokens") or 0
            cost = usage.get("cost")
            totals["cost"] += cost if isinstance(cost, (int, float)) else 0.0
            totals["seconds"] += time.monotonic() - call_start
            try:
                return parse_json_response(raw_response)
            except json.JSONDecodeError as decode_error:
                error = decode_error
                print(
                    f"  [WARN] {label}: malformed JSON ({decode_error})",
                    file=sys.stderr,
                    flush=True,
                )
        raise RuntimeError(f"{label}: malformed JSON after one retry: {error}")

    def synth_call(
        label: str,
        sections: list[str],
        chunk: list[dict],
        call_note: str = "",
    ) -> dict:
        user_message = prompts["identity_synth_user"].format(
            character=character,
            seasons=", ".join(str(season) for season in seasons),
            n_scenes=scene_count,
            sections_and_caps=format_section_caps(sections),
            call_note=f"\n{call_note}\n" if call_note else "",
            observations_by_section=format_observations_by_section(chunk),
        )
        return run_call(label, user_message).get("sections") or {}

    def split_section(section: str, chunk: list[dict]) -> list[dict]:
        """Two half calls plus one merge call for an oversized section."""
        middle = len(chunk) // 2
        halves = []
        for index, half in enumerate((chunk[:middle], chunk[middle:]), start=1):
            note = (
                f"These are the observations of half {index} of 2 for `{section}`. "
                "Another call covers the other half and a later call merges the "
                "two, so consolidate this half on its own."
            )
            raw = synth_call(f"{section} {index}/2", [section], half, note)
            halves.append(raw.get(section) or [])
        merged = run_call(
            f"{section} merge",
            MERGE_USER_TEMPLATE.format(
                character=character,
                section=section,
                cap=SECTION_CAPS[section],
                first_half=json.dumps(halves[0], indent=2, ensure_ascii=False),
                second_half=json.dumps(halves[1], indent=2, ensure_ascii=False),
            ),
        )
        return merged.get("items") or []

    raw_sections: dict[str, list[dict]] = {}
    dropped_out_of_group = 0
    for group_label, group_sections in SECTION_GROUPS:
        present = [section for section in group_sections if by_section.get(section)]
        oversized = [
            section for section in present
            if len(by_section[section]) > split_threshold
        ]
        regular = [section for section in present if section not in oversized]
        if regular:
            covered = set(regular)
            chunk = [
                observation for observation in observations
                if observation["section"] in covered
            ]
            for section, items in synth_call(group_label, regular, chunk).items():
                if section in regular:
                    raw_sections.setdefault(section, []).extend(items or [])
                else:
                    dropped_out_of_group += len(items or [])
        for section in oversized:
            raw_sections.setdefault(section, []).extend(
                split_section(section, by_section[section])
            )

    print(
        f"  [total] {totals['calls']} calls, {totals['seconds']:.1f}s, "
        f"{totals['prompt_tokens']}+{totals['completion_tokens']} tok, "
        f"${totals['cost']:.4f}",
        flush=True,
    )
    sections, counts = validate_sections(raw_sections, observations)
    counts["dropped_out_of_group"] = dropped_out_of_group
    document = {
        "character": character,
        "seasons": seasons,
        "sections": sections,
        "stats": count_stats(sections),
    }
    return document, counts


def main():
    parser = argparse.ArgumentParser(
        description="Consolidate identity observations into the synth file"
    )
    parser.add_argument("--character", required=True, help="Target character name")
    parser.add_argument("--seasons", default="1", help="Season range: '1', '1-3'")
    parser.add_argument("--obs", type=Path, help="Path to the identity_pass1 JSONL")
    parser.add_argument(
        "--model",
        default=DEFAULT_PASS2_MODEL,
        help=f"Synthesis model (default: {DEFAULT_PASS2_MODEL})",
    )
    parser.add_argument("--out", type=Path, help="Path to the synth JSON output")
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"HTTP read timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS})",
    )
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: Set OPENROUTER_API_KEY in .env or environment", file=sys.stderr)
        sys.exit(1)

    seasons = parse_seasons(args.seasons)
    slug = f"{args.character.lower().replace(' ', '_')}_{season_slug(seasons)}"
    obs_path = args.obs or OUTPUT_DIR / f"{slug}_identity_pass1.jsonl"
    out_path = args.out or OUTPUT_DIR / f"{slug}_identity_pass2.json"
    if not obs_path.exists():
        print(f"ERROR: Observation file not found: {obs_path}", file=sys.stderr)
        sys.exit(1)

    observations, obs_stats = load_observations(obs_path)
    behavior = behavior_observations(observations)
    print(
        f"[Load] {obs_path}: {obs_stats['scenes']} relevant scenes "
        f"({obs_stats['skipped_scenes']} skipped), {len(behavior)} behavior "
        f"observations, {obs_stats['dropped_no_quote']} dropped (no quote), "
        f"{obs_stats['dropped_unconfirmed']} dropped (unconfirmed)"
    )
    if not behavior:
        print("ERROR: No behavior observations to synthesize", file=sys.stderr)
        sys.exit(1)

    prompts = {
        "identity_synth_system": _load_prompt("identity_synth_system.md"),
        "identity_synth_user": _load_prompt("identity_synth_user.md"),
    }
    print(f"[Model] {args.model}")

    client = OpenRouterClient(api_key, timeout=args.timeout)
    try:
        document, counts = synthesize(
            client,
            args.model,
            args.character,
            seasons,
            behavior,
            obs_stats["scenes"],
            prompts,
        )
    finally:
        client.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as output_file:
        json.dump(document, output_file, indent=2, ensure_ascii=False)

    item_total = sum(len(items) for items in document["sections"].values())
    print(
        f"\n[Synth] {item_total} items kept — "
        f"{counts['dropped_no_evidence']} dropped (evidence not in input), "
        f"{counts['dropped_verbatim_text']} dropped (quote or name in text), "
        f"{counts['dropped_no_text']} dropped (no text), "
        f"{counts['dropped_unknown_section']} dropped (unknown section), "
        f"{counts['dropped_out_of_group']} dropped (section not in the call)"
    )
    print(
        f"[Synth] high={document['stats']['high']} "
        f"needs_review={document['stats']['needs_review']}"
    )
    print(f"[Synth] Output: {out_path}")


if __name__ == "__main__":
    main()
