#!/usr/bin/env python3
"""Two-pass preference extractor: transcript -> 2x14 context-attribute matrix.

Pass 1 (small model): Filter scenes by relevance to IPaS attributes + classify context.
Pass 2 (large model): Apply rubric to filtered segments → determine settings.

Context grid: 2 contexts (Work / Personal) x 14 active IPaS attributes = 28 cells.

Usage:
    # Pilot: Alex, S01 only
    python data/extractor/extract.py --character Alex --seasons 1 --pilot

    # Full: Alex, all seasons
    python data/extractor/extract.py --character Alex --seasons 1-10

    # Resume from saved Pass 1 output
    python data/extractor/extract.py --character Alex --pass2-only --pass1-file data/extraction/alex_s01_preference_pass1.jsonl

    # Identity observations only (independent line, own output file)
    python data/extractor/extract.py --character Alex --seasons 1 --identity

Environment:
    OPENROUTER_API_KEY  — loaded from .env or environment
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

from dotenv import load_dotenv
import httpx

# Load .env from project root
load_dotenv(Path(__file__).parent.parent.parent / ".env")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "transcripts" / "parsed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "extraction"

# OpenRouter models — override with --pass1-model / --pass2-model
# If an ID doesn't resolve, consult https://openrouter.ai/models and adjust.
DEFAULT_PASS1_MODEL = "google/gemini-2.5-pro"        # filter + classify per scene
DEFAULT_PASS2_MODEL = "anthropic/claude-sonnet-4.5"  # rubric reasoning per cell

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# IPaS taxonomy: 4 dimensions, 14 active attributes
IPAS_ATTRIBUTES = {
    "expression_style": [
        "tone_formality",
        "verbosity",
        "emotional_engagement",
        "guidance_level",
    ],
    "disclosure": [
        "reasoning_visibility",
        "uncertainty_expression",
        "process_visibility",
    ],
    "initiative_autonomy": [
        "autonomy_level",
        "proactive_outreach",
        "task_expansion",
        "solution_breadth",
        "capability_boundary",
    ],
    "information_flow": [
        "information_elicitation",
        "topic_management",
    ],
}

ALL_ATTRIBUTES = []
for attrs in IPAS_ATTRIBUTES.values():
    ALL_ATTRIBUTES.extend(attrs)

# 2 interaction contexts (Work / Personal) — see PA_Interaction_Preference.md.
CONTEXTS = [
    "work",
    "personal",
]

CONTEXT_DESCRIPTIONS = {
    "work": "Professional tasks — research, analysis, problem-solving, presentations, meetings, client communication",
    "personal": "Personal life tasks and interactions — personal decisions, daily routines, social events, communicating with friends/family, hobbies, personal problem-solving",
}

# Attribute settings reference (for prompts)
ATTRIBUTE_SETTINGS = {
    "tone_formality": "Casual / Consultative / Formal",
    "verbosity": "Terse / Detailed",
    "emotional_engagement": "Task-focused / Relationship-focused",
    "guidance_level": "Assumed / Guided",
    "reasoning_visibility": "Show / Hide",
    "uncertainty_expression": "Express / Hide",
    "process_visibility": "Silent / Bookend / Full narration",
    "autonomy_level": "Reactive / Self-directed / Autonomous",
    "proactive_outreach": "Low / High",
    "task_expansion": "Low / High",
    "solution_breadth": "Low / High",
    "capability_boundary": "Suggest alternatives / Find and hand off",
    "information_elicitation": "Infer / Structured / Iterative",
    "topic_management": "Organize / One-at-a-time",
}

# Identity observation sections: 29 behavior labels + 15 bigfive.<facet> + 8 jung.<fn> = 52.
IDENTITY_BEHAVIOR_SECTIONS = [
    "life.occupation",
    "life.living",
    "life.relationship",
    "life.routine",
    "life.hobby",
    "personality_trait",
    "trigger.irritated_by",
    "trigger.pleased_by",
    "speech.tone",
    "speech.vocabulary",
    "speech.sentence_pattern",
    "speech.catchphrase",
    "speech.quirk",
    "register.close",
    "register.colleague",
    "register.institution",
    "register.stranger_or_service",
    "reaction.to_others.gets_it_wrong",
    "reaction.to_others.gets_it_right",
    "reaction.to_others.questions_them",
    "reaction.to_others.acts_without_asking",
    "reaction.to_events.plan_disrupted",
    "reaction.to_events.bad_outcome",
    "reaction.to_events.demand_from_others",
    "reaction.to_events.conflict_with_third_party",
    "reaction.to_events.own_error_exposed",
    "act",
    "knowledge.expert_in",
    "knowledge.weak_in",
]

# BFI-2 facets, 3 per dimension — see Personality_Model_Rubrics.md.
BIG_FIVE_FACETS = [
    "intellectual_curiosity",
    "aesthetic_sensitivity",
    "creative_imagination",
    "organization",
    "productiveness",
    "responsibility",
    "sociability",
    "assertiveness",
    "energy_level",
    "compassion",
    "respectfulness",
    "trust",
    "anxiety",
    "depression",
    "emotional_volatility",
]

JUNG_FUNCTIONS = ["Ni", "Ne", "Si", "Se", "Ti", "Te", "Fi", "Fe"]

IDENTITY_SECTIONS = (
    IDENTITY_BEHAVIOR_SECTIONS
    + [f"bigfive.{facet}" for facet in BIG_FIVE_FACETS]
    + [f"jung.{function}" for function in JUNG_FUNCTIONS]
)

# ---------------------------------------------------------------------------
# Prompts — loaded from scripts/prompts/*.md
# ---------------------------------------------------------------------------

PROMPTS_DIR = Path(__file__).parent / "prompts"


def _load_prompt(name: str) -> str:
    """Load a prompt template from the prompts directory."""
    path = PROMPTS_DIR / name
    if not path.exists():
        print(f"ERROR: Prompt file not found: {path}", file=sys.stderr)
        sys.exit(1)
    return path.read_text().strip()


def load_prompts() -> dict[str, str]:
    """Load all prompt templates. Returns dict keyed by short name."""
    return {
        "pass1_system": _load_prompt("pass1_system.md"),
        "pass1_user": _load_prompt("pass1_user.md"),
        "pass2_system": _load_prompt("pass2_system.md"),
        "pass2_user": _load_prompt("pass2_user.md"),
    }


def load_identity_prompts() -> dict[str, str]:
    """Load the identity-observation prompt templates."""
    return {
        "identity_obs_system": _load_prompt("identity_obs_system.md"),
        "identity_obs_user": _load_prompt("identity_obs_user.md"),
    }


# Rubric text per attribute — loaded from file or inline
# These map to Pattern_to_Preference_Rubrics.md content
def load_rubric(attribute: str, rubric_path: Optional[Path] = None) -> str:
    """Load rubric text for an attribute.

    If rubric_path is provided, reads from that file.
    Otherwise returns a minimal rubric from the inline definitions.
    """
    if rubric_path and rubric_path.exists():
        content = rubric_path.read_text()
        # Try to extract the section for this attribute
        # The rubric file uses ### headers like "### 1. Tone & Formality"
        attr_name_map = {
            "tone_formality": "Tone & Formality",
            "verbosity": "Verbosity",
            "emotional_engagement": "Emotional Engagement",
            "guidance_level": "Guidance Level",
            "reasoning_visibility": "Reasoning Visibility",
            "uncertainty_expression": "Uncertainty Expression",
            "process_visibility": "Process Visibility",
            "autonomy_level": "Autonomy Level",
            "proactive_outreach": "Proactive Outreach",
            "task_expansion": "Task Expansion",
            "solution_breadth": "Solution Breadth",
            "capability_boundary": "Capability Boundary",
            "information_elicitation": "Information Elicitation",
            "topic_management": "Topic Management",
        }
        header = attr_name_map.get(attribute, attribute)
        # Find section between this header and next ### or ## header
        import re
        pattern = rf"###\s+\d+\.\s+{re.escape(header)}(.*?)(?=\n###|\n##[^#]|\Z)"
        match = re.search(pattern, content, re.DOTALL)
        if match:
            return match.group(0).strip()

    # Fallback: minimal rubric from settings
    return f"Settings: {ATTRIBUTE_SETTINGS.get(attribute, 'Unknown')}\nNo detailed rubric available — use general principles from the system prompt."


# Attribute descriptions for Pass 2 prompts
ATTRIBUTE_DESCRIPTIONS = {
    "tone_formality": "Communication register preference — what level of formality does the character expect?",
    "verbosity": "Information load — what level of detail per interaction does the character prefer?",
    "emotional_engagement": "Socioemotional orientation — how much relational vs task-focused engagement?",
    "guidance_level": "Common ground assumption — how much familiarity does the character assume/expect?",
    "reasoning_visibility": "Transparency preference — does the character need to see reasoning and evidence?",
    "uncertainty_expression": "Uncertainty communication — does the character want uncertainty expressed or hidden?",
    "process_visibility": "Monitoring-blunting style — does the character want to see process steps?",
    "autonomy_level": "Control vs trust — how much does the character want to stay in control vs delegate?",
    "proactive_outreach": "Receptiveness to unsolicited input — does the character welcome or reject proactive suggestions?",
    "task_expansion": "Exploration scope — does the character want scope expanded beyond what was asked?",
    "solution_breadth": "Maximizing vs satisficing — single best answer or multiple options?",
    "capability_boundary": "Handling limitations — suggest workarounds or hand off to someone else?",
    "information_elicitation": "Ambiguity tolerance — does the character want to be asked for clarification or have things inferred?",
    "topic_management": "Cognitive organization — organized grouping, or one topic at a time?",
}


# ---------------------------------------------------------------------------
# API Client
# ---------------------------------------------------------------------------

class OpenRouterClient:
    """Thin wrapper around OpenRouter chat completions API."""

    def __init__(self, api_key: str, timeout: float = 120.0):
        self.api_key = api_key
        self.client = httpx.Client(timeout=timeout)
        # Usage block of the most recent successful call (tokens, and cost when
        # include_usage was set). Read by run_identity_obs for per-call logging.
        self.last_usage: dict = {}

    def chat(
        self,
        model: str,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        retries: int = 3,
        include_usage: bool = False,
    ) -> str:
        """Send a chat completion request. Returns the assistant message content."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/mempa-bench",
            "X-Title": "MemPABench Preference Extractor",
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if include_usage:
            payload["usage"] = {"include": True}

        for attempt in range(retries):
            try:
                provider_response = self.client.post(
                    OPENROUTER_URL,
                    headers=headers,
                    json=payload,
                )
                provider_response.raise_for_status()
                response_payload = provider_response.json()
                self.last_usage = response_payload.get("usage") or {}
                choice = response_payload["choices"][0]
                if choice["message"].get("content") is None:
                    # Upstream error (e.g. finish_reason=error with a reasoning
                    # block but no content): retry like a transport failure.
                    raise KeyError(f"empty content (finish_reason={choice.get('finish_reason')})")
                return choice["message"]["content"]
            except (httpx.HTTPStatusError, httpx.ReadTimeout, KeyError) as exception:
                if attempt < retries - 1:
                    wait = 2 ** (attempt + 1)
                    print(
                        f"  [RETRY] {exception} — waiting {wait}s",
                        file=sys.stderr,
                    )
                    time.sleep(wait)
                else:
                    raise

    def close(self):
        self.client.close()


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_scenes(
    character: str,
    seasons: list[int],
    transcripts_dir: Path = DATA_DIR,
) -> list[dict]:
    """Load all scenes involving the target character, grouped by scene.

    Returns list of scene dicts:
    {
        "season": int, "episode": int, "scene_id": int,
        "scene_description": str,
        "turns": [{"speaker": str, "text": str, "stage_direction": str|None, ...}]
    }
    """
    scenes = {}  # (season, episode, scene_id) → scene dict

    for season in seasons:
        season_dir = transcripts_dir / f"s{season:02d}"
        if not season_dir.exists():
            print(f"[WARN] Season dir not found: {season_dir}", file=sys.stderr)
            continue

        for ep_file in sorted(season_dir.glob(f"s{season:02d}e*.jsonl")):
            with open(ep_file) as f:
                for line in f:
                    transcript_record = json.loads(line)
                    scene_key = (
                        transcript_record["season"],
                        transcript_record["episode"],
                        transcript_record["scene_id"],
                    )

                    if scene_key not in scenes:
                        scenes[scene_key] = {
                            "season": transcript_record["season"],
                            "episode": transcript_record["episode"],
                            "scene_id": transcript_record["scene_id"],
                            "scene_description": transcript_record["scene_description"],
                            "turns": [],
                            "has_target": False,
                        }

                    turn = {
                        "speaker": transcript_record["speaker"],
                        "text": transcript_record["raw_text"],
                        "stage_direction": transcript_record.get("stage_direction"),
                        "is_stage_direction": transcript_record["is_stage_direction"],
                    }
                    scenes[scene_key]["turns"].append(turn)

                    if (
                        transcript_record["speaker"]
                        and transcript_record["speaker"].lower() == character.lower()
                    ):
                        scenes[scene_key]["has_target"] = True

    # Only return scenes where the target character appears
    target_scenes = [scene for scene in scenes.values() if scene["has_target"]]
    target_scenes.sort(
        key=lambda scene: (scene["season"], scene["episode"], scene["scene_id"])
    )
    return target_scenes


def format_scene_text(scene: dict) -> str:
    """Format a scene's turns into readable transcript text."""
    lines = []
    for turn in scene["turns"]:
        if turn["is_stage_direction"]:
            lines.append(f"  [{turn['stage_direction']}]")
        else:
            stage_direction_text = (
                f" ({turn['stage_direction']})" if turn.get("stage_direction") else ""
            )
            speaker = turn["speaker"] or "???"
            text = turn["text"] or ""
            lines.append(f"{speaker}{stage_direction_text}: {text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pass 1: Filter + Classify
# ---------------------------------------------------------------------------

def run_pass1(
    client: OpenRouterClient,
    model: str,
    character: str,
    scenes: list[dict],
    output_path: Path,
    prompts: dict[str, str],
) -> list[dict]:
    """Run Pass 1: filter scenes and tag attributes + contexts.

    Saves results incrementally to output_path.
    Returns list of Pass 1 results.
    """
    system_prompt = prompts["pass1_system"]
    user_template = prompts["pass1_user"]

    pass1_results = []
    # Load any existing results for resumability
    processed_scene_refs = set()
    if output_path.exists():
        with open(output_path) as input_file:
            for line in input_file:
                pass1_result = json.loads(line)
                processed_scene_refs.add(pass1_result["scene_ref"])
                pass1_results.append(pass1_result)
        print(
            f"[Pass 1] Resuming — {len(processed_scene_refs)} "
            "scenes already processed"
        )

    total = len(scenes)
    relevant_count = 0
    total_cost = 0.0

    with open(output_path, "a") as output_file:
        for scene_index, scene in enumerate(scenes):
            scene_ref = f"S{scene['season']:02d}E{scene['episode']:02d} Scene {scene['scene_id']}"
            if scene_ref in processed_scene_refs:
                if any(
                    evidence_record.get("relevant")
                    for evidence_record in pass1_results
                    if evidence_record["scene_ref"] == scene_ref
                ):
                    relevant_count += 1
                continue

            scene_text = format_scene_text(scene)
            # Skip very short scenes (< 3 turns) — unlikely to have preference evidence
            dialogue_turns = [t for t in scene["turns"] if not t["is_stage_direction"]]
            if len(dialogue_turns) < 3:
                pass1_result = {
                    "scene_ref": scene_ref,
                    "relevant": False,
                    "context": None,
                    "context_reasoning": "Scene too short (< 3 dialogue turns)",
                    "attributes": [],
                }
                pass1_results.append(pass1_result)
                output_file.write(json.dumps(pass1_result, ensure_ascii=False) + "\n")
                output_file.flush()
                continue

            user_message = user_template.format(
                character=character,
                season=scene["season"],
                episode=scene["episode"],
                scene_id=scene["scene_id"],
                scene_description=scene["scene_description"] or "(no description)",
                scene_text=scene_text,
            )

            call_start = time.monotonic()
            try:
                raw_response = client.chat(
                    model=model,
                    system=system_prompt,
                    user=user_message,
                    include_usage=True,
                )
                # Parse JSON from response (handle markdown code blocks)
                response_json = raw_response.strip()
                if response_json.startswith("```"):
                    response_json = response_json.split("\n", 1)[1]
                    response_json = response_json.rsplit("```", 1)[0]
                pass1_result = json.loads(response_json)
                pass1_result["scene_ref"] = scene_ref  # Normalize
            except (json.JSONDecodeError, Exception) as exception:
                print(
                    f"  [WARN] Pass 1 failed for {scene_ref}: {exception}",
                    file=sys.stderr,
                )
                pass1_result = {
                    "scene_ref": scene_ref,
                    "relevant": False,
                    "context": None,
                    "context_reasoning": f"Parse error: {exception}",
                    "attributes": [],
                    "_raw": (
                        raw_response
                        if "raw_response" in dir()
                        else str(exception)
                    ),
                }

            pass1_results.append(pass1_result)
            output_file.write(json.dumps(pass1_result, ensure_ascii=False) + "\n")
            output_file.flush()

            if pass1_result.get("relevant"):
                relevant_count += 1
                attribute_count = len(pass1_result.get("attributes", []))
                result_text = (
                    f"{pass1_result.get('context', '?')} "
                    f"({attribute_count} attributes)"
                )
            else:
                result_text = "not relevant"

            usage = getattr(client, "last_usage", {}) or {}
            call_cost = usage.get("cost")
            if isinstance(call_cost, (int, float)):
                total_cost += call_cost
            print(
                f"  [{scene_index + 1}/{total}] {scene_ref} → {result_text} "
                f"({_format_call_cost(usage, time.monotonic() - call_start)})",
                flush=True,
            )
            time.sleep(0.5)  # Rate-limit guard

    print(
        f"\n[Pass 1] Done: {len(pass1_results)} scenes processed, "
        f"{relevant_count} relevant (${total_cost:.4f} total)"
    )
    return pass1_results


# ---------------------------------------------------------------------------
# Identity observation pass (independent of Pass 1 / Pass 2)
# ---------------------------------------------------------------------------

def _format_call_cost(usage: dict, elapsed_seconds: float) -> str:
    """Format one call's tokens / seconds / cost for the per-call log line."""
    cost = usage.get("cost")
    cost_text = f"${cost:.4f}" if isinstance(cost, (int, float)) else "$?"
    return (
        f"{elapsed_seconds:.1f}s, "
        f"{usage.get('prompt_tokens', 0)}+{usage.get('completion_tokens', 0)} tok, "
        f"{cost_text}"
    )


def filter_identity_observations(observations: list) -> tuple[list[dict], int, int]:
    """Apply the two hard rules to one scene's observations.

    Drops observations with no verbatim quote, then observations whose section
    is not one of the 52 identity sections.
    Returns (kept, dropped_no_quote, dropped_bad_section).
    """
    kept = []
    dropped_no_quote = 0
    dropped_bad_section = 0
    for observation in observations or []:
        if not isinstance(observation, dict):
            dropped_bad_section += 1
            continue
        quote = observation.get("quote")
        if not isinstance(quote, str) or not quote.strip():
            dropped_no_quote += 1
            continue
        if observation.get("section") not in IDENTITY_SECTIONS:
            dropped_bad_section += 1
            continue
        kept.append(observation)
    return kept, dropped_no_quote, dropped_bad_section


def run_identity_obs(
    client: OpenRouterClient,
    model: str,
    character: str,
    scenes: list[dict],
    output_path: Path,
    prompts: dict[str, str],
) -> list[dict]:
    """Record per-scene identity observations for the target character.

    One line per scene, saved incrementally to output_path.
    Returns the list of observation records.
    """
    system_prompt = prompts["identity_obs_system"]
    user_template = prompts["identity_obs_user"]

    obs_results = []
    # Load any existing results for resumability
    processed_scene_refs = set()
    if output_path.exists():
        with open(output_path) as input_file:
            for line in input_file:
                obs_record = json.loads(line)
                processed_scene_refs.add(obs_record["scene_ref"])
                obs_results.append(obs_record)
        print(
            f"[Identity] Resuming — {len(processed_scene_refs)} "
            "scenes already processed"
        )

    total = len(scenes)
    kept_count = 0
    dropped_no_quote_total = 0
    dropped_bad_section_total = 0
    total_cost = 0.0

    with open(output_path, "a") as output_file:
        for scene_index, scene in enumerate(scenes):
            scene_ref = f"S{scene['season']:02d}E{scene['episode']:02d} Scene {scene['scene_id']}"
            if scene_ref in processed_scene_refs:
                continue

            user_message = user_template.format(
                character=character,
                season=scene["season"],
                episode=scene["episode"],
                scene_id=scene["scene_id"],
                scene_description=scene["scene_description"] or "(no description)",
                scene_text=format_scene_text(scene),
            )

            call_start = time.monotonic()
            try:
                raw_response = client.chat(
                    model=model,
                    system=system_prompt,
                    user=user_message,
                    include_usage=True,
                )
                # Parse JSON from response (handle markdown code blocks)
                response_json = raw_response.strip()
                if response_json.startswith("```"):
                    response_json = response_json.split("\n", 1)[1]
                    response_json = response_json.rsplit("```", 1)[0]
                parsed = json.loads(response_json)
                kept, dropped_no_quote, dropped_bad_section = (
                    filter_identity_observations(parsed.get("observations"))
                )
                obs_record = {
                    "scene_ref": scene_ref,  # Normalize
                    "relevant": bool(parsed.get("relevant")),
                    "observations": kept,
                }
                kept_count += len(kept)
                dropped_no_quote_total += dropped_no_quote
                dropped_bad_section_total += dropped_bad_section
            except (json.JSONDecodeError, Exception) as exception:
                print(
                    f"  [WARN] Identity pass failed for {scene_ref}: {exception}",
                    file=sys.stderr,
                )
                obs_record = {
                    "scene_ref": scene_ref,
                    "relevant": False,
                    "observations": [],
                    "parse_error": True,
                }

            usage = getattr(client, "last_usage", {}) or {}
            call_cost = usage.get("cost")
            if isinstance(call_cost, (int, float)):
                total_cost += call_cost
            print(
                f"  [{scene_index + 1}/{total}] {scene_ref} → "
                f"{len(obs_record['observations'])} obs "
                f"({_format_call_cost(usage, time.monotonic() - call_start)})",
                flush=True,
            )

            obs_results.append(obs_record)
            output_file.write(json.dumps(obs_record, ensure_ascii=False) + "\n")
            output_file.flush()
            time.sleep(0.5)  # Rate-limit guard

    print(
        f"\n[Identity] Done: {len(obs_results)} scenes, "
        f"{kept_count} observations kept, "
        f"{dropped_no_quote_total} dropped (no quote), "
        f"{dropped_bad_section_total} dropped (unknown section), "
        f"${total_cost:.4f} total"
    )
    print(f"[Identity] Output: {output_path}")
    return obs_results


# ---------------------------------------------------------------------------
# Pass 2: Rubric Application
# ---------------------------------------------------------------------------

def group_evidence_by_attribute_context(pass1_results: list[dict]) -> dict:
    """Group Pass 1 evidence by (attribute, context) pairs.

    Returns: {(attribute, context): [evidence_items]}
    """
    evidence_groups = {}
    for evidence_record in pass1_results:
        if not evidence_record.get("relevant"):
            continue
        context_name = evidence_record.get("context")
        if not context_name:
            continue
        for attribute_evidence in evidence_record.get("attributes", []):
            attribute_name = attribute_evidence.get("attribute")
            if not attribute_name or attribute_name not in ALL_ATTRIBUTES:
                continue
            group_key = (attribute_name, context_name)
            if group_key not in evidence_groups:
                evidence_groups[group_key] = []
            evidence_groups[group_key].append({
                "scene_ref": evidence_record["scene_ref"],
                "evidence_type": attribute_evidence.get(
                    "evidence_type", "unknown"
                ),
                "evidence": attribute_evidence.get("evidence", ""),
                "signal_direction": attribute_evidence.get("signal_direction", ""),
                "asymmetry": attribute_evidence.get("asymmetry"),
            })
    return evidence_groups


def format_evidence_segments(evidence_items: list[dict]) -> str:
    """Format grouped evidence items for Pass 2 prompt."""
    lines = []
    for evidence_index, evidence_record in enumerate(evidence_items, 1):
        lines.append(
            f"### Evidence {evidence_index} ({evidence_record['scene_ref']})"
        )
        lines.append(f"Type: {evidence_record['evidence_type']}")
        lines.append(f"Evidence: {evidence_record['evidence']}")
        lines.append(f"Signal direction: {evidence_record['signal_direction']}")
        if evidence_record.get("asymmetry"):
            lines.append(f"Asymmetry note: {evidence_record['asymmetry']}")
        lines.append("")
    return "\n".join(lines)


def run_pass2(
    client: OpenRouterClient,
    model: str,
    character: str,
    pass1_results: list[dict],
    rubric_path: Optional[Path],
    output_path: Path,
    prompts: dict[str, str],
    cells: Optional[set[tuple[str, str]]] = None,
) -> dict:
    """Run Pass 2: determine settings for each (attribute, context) pair.

    Returns the 2x14 runtime matrix as a nested dict: {context: {attribute: result}}.

    `cells` restricts the run to those (attribute, context) pairs; the returned
    matrix (and `output_path`) then holds only those cells.
    """
    system_prompt = prompts["pass2_system"]
    user_template = prompts["pass2_user"]
    evidence_groups = group_evidence_by_attribute_context(pass1_results)

    if cells:
        evidence_groups = {
            group_key: evidence_items
            for group_key, evidence_items in evidence_groups.items()
            if group_key in cells
        }
        target_pairs = sorted(cells)
        contexts = [
            context_name
            for context_name in CONTEXTS
            if any(context_name == pair[1] for pair in target_pairs)
        ]
        print(
            f"\n[Pass 2] Restricted to {len(target_pairs)} cell(s): "
            + ", ".join(f"{context}.{attribute}" for attribute, context in target_pairs)
        )
    else:
        target_pairs = [
            (attribute_name, context_name)
            for context_name in CONTEXTS
            for attribute_name in ALL_ATTRIBUTES
        ]
        contexts = list(CONTEXTS)

    print(
        f"\n[Pass 2] {len(evidence_groups)} "
        "(attribute, context) pairs with evidence"
    )

    # Show coverage summary
    for context_name in contexts:
        attributes_in_scope = [
            attribute_name
            for attribute_name, pair_context in target_pairs
            if pair_context == context_name
        ]
        attributes_with_evidence = [
            attribute_name
            for attribute_name in attributes_in_scope
            if (attribute_name, context_name) in evidence_groups
        ]
        print(
            f"  {context_name}: "
            f"{len(attributes_with_evidence)}/{len(attributes_in_scope)} "
            "attributes have evidence"
        )

    pass2_matrix = {context_name: {} for context_name in contexts}

    # Load existing results for resumability.
    # IMPORTANT: only preload cells with real settings. Empty "no evidence"
    # placeholders must be re-processed (otherwise Pass 2 silently skips
    # everything if a previous aborted run left placeholders behind).
    existing_matrix = {}
    if output_path.exists():
        with open(output_path) as input_file:
            existing_matrix = json.load(input_file)
            for context_name in contexts:
                if context_name in existing_matrix:
                    pass2_matrix[context_name] = {
                        attribute_name: cell
                        for attribute_name, cell in existing_matrix[
                            context_name
                        ].items()
                        if cell.get("setting") is not None
                    }
        existing_count = sum(
            len(context_cells) for context_cells in pass2_matrix.values()
        )
        if existing_count > 0:
            print(f"[Pass 2] Resuming — {existing_count} real cells preloaded "
                  f"(empty placeholders will be reprocessed)")

    total_cells = len(evidence_groups)
    processed = 0
    total_cost = 0.0

    for (
        attribute_name,
        context_name,
    ), evidence_items in sorted(evidence_groups.items()):
        # Skip if already processed
        if (
            context_name in pass2_matrix
            and attribute_name in pass2_matrix[context_name]
        ):
            processed += 1
            continue

        rubric_text = load_rubric(attribute_name, rubric_path)
        evidence_text = format_evidence_segments(evidence_items)

        user_message = user_template.format(
            character=character,
            attribute=attribute_name,
            attribute_description=ATTRIBUTE_DESCRIPTIONS.get(
                attribute_name, attribute_name
            ),
            settings=ATTRIBUTE_SETTINGS.get(attribute_name, "Unknown"),
            context=context_name,
            context_description=CONTEXT_DESCRIPTIONS.get(
                context_name, context_name
            ),
            rubric=rubric_text,
            evidence_segments=evidence_text,
        )

        call_start = time.monotonic()
        try:
            raw_response = client.chat(
                model=model,
                system=system_prompt,
                user=user_message,
                include_usage=True,
            )
            response_json = raw_response.strip()
            if response_json.startswith("```"):
                response_json = response_json.split("\n", 1)[1]
                response_json = response_json.rsplit("```", 1)[0]
            pass2_result = json.loads(response_json)
        except (json.JSONDecodeError, Exception) as exception:
            print(
                f"  [WARN] Pass 2 failed for "
                f"{attribute_name}/{context_name}: {exception}",
                file=sys.stderr,
            )
            pass2_result = {
                "attribute": attribute_name,
                "context": context_name,
                "setting": None,
                "confidence": "Low",
                "evidence_summary": f"Parse error: {exception}",
                "production_evidence": [],
                "reception_evidence": [],
                "asymmetry": None,
                "context_note": None,
            }

        pass2_matrix[context_name][attribute_name] = pass2_result
        processed += 1

        usage = getattr(client, "last_usage", {}) or {}
        call_cost = usage.get("cost")
        if isinstance(call_cost, (int, float)):
            total_cost += call_cost
        confidence = pass2_result.get("confidence", "?")
        setting = pass2_result.get("setting", "?")
        print(
            f"  [{processed}/{total_cells}] {attribute_name} / "
            f"{context_name} → {setting} ({confidence}) "
            f"({_format_call_cost(usage, time.monotonic() - call_start)})",
            flush=True,
        )

        # Save incrementally
        with open(output_path, "w") as output_file:
            json.dump(pass2_matrix, output_file, indent=2, ensure_ascii=False)

    # Fill empty cells with "no evidence"
    for attribute_name, context_name in target_pairs:
        if attribute_name not in pass2_matrix[context_name]:
            pass2_matrix[context_name][attribute_name] = {
                "attribute": attribute_name,
                "context": context_name,
                "setting": None,
                "confidence": "Low",
                "evidence_summary": "No evidence found in Pass 1 for this attribute in this context.",
                "production_evidence": [],
                "reception_evidence": [],
                "asymmetry": None,
                "context_note": None,
            }

    # Final save
    with open(output_path, "w") as output_file:
        json.dump(pass2_matrix, output_file, indent=2, ensure_ascii=False)

    print(f"\n[Pass 2] Done: matrix saved to {output_path} (${total_cost:.4f} total)")
    return pass2_matrix


# ---------------------------------------------------------------------------
# Output Formatting
# ---------------------------------------------------------------------------

def print_pass1_summary(pass1_results: list[dict]):
    """Print a detailed Pass 1 summary: context distribution × attribute coverage heatmap."""
    relevant_evidence = [
        evidence_record
        for evidence_record in pass1_results
        if evidence_record.get("relevant")
    ]
    total = len(pass1_results)

    print(f"\n{'='*70}")
    print(f"  Pass 1 Summary: {len(relevant_evidence)}/{total} scenes relevant")
    print(f"{'='*70}")

    # Context distribution
    context_counts = {}
    for evidence_record in relevant_evidence:
        context_name = evidence_record.get("context", "unknown")
        context_counts[context_name] = context_counts.get(context_name, 0) + 1

    print(f"\n  Context Distribution:")
    for context_name in CONTEXTS:
        count = context_counts.get(context_name, 0)
        bar = "#" * min(count, 40)
        print(f"    {context_name:<22} {count:>3}  {bar}")
    unknown = context_counts.get("unknown", 0)
    if unknown:
        print(f"    {'unknown':<22} {unknown:>3}")

    # Attribute × context heatmap
    attribute_context_counts = {}
    attribute_totals = {}
    for evidence_record in relevant_evidence:
        context_name = evidence_record.get("context")
        for attribute_evidence in evidence_record.get("attributes", []):
            attribute_name = attribute_evidence.get("attribute")
            if attribute_name:
                group_key = (attribute_name, context_name)
                attribute_context_counts[group_key] = (
                    attribute_context_counts.get(group_key, 0) + 1
                )
                attribute_totals[attribute_name] = (
                    attribute_totals.get(attribute_name, 0) + 1
                )

    context_labels = {
        "work": "Work",
        "personal": "Pers",
    }

    print(f"\n  Attribute × Context (evidence count):")
    header = f"    {'Attribute':<25}" + "".join(
        f"{context_labels.get(context_name, context_name):>6}"
        for context_name in CONTEXTS
    ) + f"{'Total':>7}"
    print(header)
    print(f"    {'-'*25}" + "------" * 2 + "-------")

    for attribute_name in ALL_ATTRIBUTES:
        row = f"    {attribute_name:<25}"
        for context_name in CONTEXTS:
            evidence_count = attribute_context_counts.get(
                (attribute_name, context_name), 0
            )
            row += f"{evidence_count or '.':>6}"
        row += f"{attribute_totals.get(attribute_name, 0):>7}"
        print(row)

    # Evidence type breakdown
    evidence_type_counts = {}
    for evidence_record in relevant_evidence:
        for attribute_evidence in evidence_record.get("attributes", []):
            evidence_type = attribute_evidence.get("evidence_type", "unknown")
            evidence_type_counts[evidence_type] = (
                evidence_type_counts.get(evidence_type, 0) + 1
            )

    print(f"\n  Evidence Types:")
    for evidence_type, count in sorted(
        evidence_type_counts.items(), key=lambda item: -item[1]
    ):
        print(f"    {evidence_type:<25} {count}")

    print()


def print_matrix_summary(matrix: dict, character: str):
    """Print a human-readable summary of the current runtime matrix."""
    print(f"\n{'='*80}")
    print(
        f"  {character} - Interaction Preference Matrix "
        f"({len(CONTEXTS)} contexts x {len(ALL_ATTRIBUTES)} attributes)"
    )
    print(f"{'='*80}\n")

    # Header
    context_labels = {
        "work": "Work",
        "personal": "Personal",
    }

    header = f"{'Attribute':<25} | " + " | ".join(
        f"{context_labels[context_name]:>12}" for context_name in CONTEXTS
    )
    print(header)
    print("-" * len(header))

    for attribute_name in ALL_ATTRIBUTES:
        row = f"{attribute_name:<25} | "
        cells = []
        for context_name in CONTEXTS:
            cell = matrix.get(context_name, {}).get(attribute_name, {})
            setting = cell.get("setting", "—")
            confidence = cell.get("confidence", "?")
            if setting is None:
                cells.append(f"{'—':>12}")
            else:
                # Truncate long settings
                setting_label = setting[:8] if len(str(setting)) > 8 else setting
                confidence_marker = {
                    "High": "H",
                    "Medium-High": "MH",
                    "Medium": "M",
                    "Low": "L",
                }.get(confidence, "?")
                cells.append(f"{setting_label}({confidence_marker}):>12")
        row += " | ".join(cells)
        print(row)

    # Stats
    total = 0
    filled = 0
    high_conf = 0
    for context_name in CONTEXTS:
        for attribute_name in ALL_ATTRIBUTES:
            total += 1
            cell = matrix.get(context_name, {}).get(attribute_name, {})
            if cell.get("setting"):
                filled += 1
                if cell.get("confidence") == "High":
                    high_conf += 1

    print(f"\nCoverage: {filled}/{total} cells filled ({filled/total*100:.0f}%)")
    print(f"High confidence: {high_conf}/{filled} filled cells ({high_conf/filled*100:.0f}% of filled)" if filled else "")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_cells(cell_spec: str) -> set[tuple[str, str]]:
    """Parse '--cells work.reasoning_visibility,personal.topic_management'.

    Returns {(attribute, context)} — the key shape used by the evidence groups.
    """
    cells = set()
    for part in cell_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if part.count(".") != 1:
            raise ValueError(f"--cells entry must be '<context>.<attribute>': {part!r}")
        context_name, attribute_name = part.split(".")
        if context_name not in CONTEXTS:
            raise ValueError(f"unknown context {context_name!r} (valid: {CONTEXTS})")
        if attribute_name not in ALL_ATTRIBUTES:
            raise ValueError(f"unknown attribute {attribute_name!r}")
        cells.add((attribute_name, context_name))
    if not cells:
        raise ValueError("--cells was empty")
    return cells


def parse_seasons(season_spec: str) -> list[int]:
    """Parse season range string like '1', '1-3', '1,3,5'."""
    seasons = []
    for part in season_spec.split(","):
        if "-" in part:
            start, end = part.split("-")
            seasons.extend(range(int(start), int(end) + 1))
        else:
            seasons.append(int(part))
    return sorted(set(seasons))


def main():
    parser = argparse.ArgumentParser(description="Two-pass preference extractor")
    parser.add_argument("--character", required=True, help="Target character name (e.g. Alex)")
    parser.add_argument("--seasons", default="1", help="Season range: '1', '1-3', '1,3,5-7'")
    parser.add_argument(
        "--transcripts-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Parsed transcript root (default: {DATA_DIR})",
    )
    parser.add_argument("--pilot", action="store_true", help="Pilot mode: process first 20 scenes only")
    parser.add_argument("--pilot-size", type=int, default=20, help="Number of scenes in pilot mode (default: 20)")
    parser.add_argument("--pass1-model", default=DEFAULT_PASS1_MODEL, help=f"Pass 1 model (default: {DEFAULT_PASS1_MODEL})")
    parser.add_argument("--pass2-model", default=DEFAULT_PASS2_MODEL, help=f"Pass 2 model (default: {DEFAULT_PASS2_MODEL})")
    parser.add_argument("--identity", action="store_true", help="Run the identity-observation pass only (independent of Pass 1 / Pass 2)")
    parser.add_argument("--identity-model", default=DEFAULT_PASS1_MODEL, help=f"Identity-observation model (default: {DEFAULT_PASS1_MODEL})")
    parser.add_argument("--pass1-only", action="store_true", help="Run Pass 1 only, skip Pass 2")
    parser.add_argument("--pass2-only", action="store_true", help="Skip Pass 1, use existing Pass 1 output")
    parser.add_argument("--pass1-file", type=Path, help="Path to existing Pass 1 JSONL output")
    parser.add_argument("--rubric", type=Path, help="Path to Pattern_to_Preference_Rubrics.md",
                        default=PROJECT_ROOT / "docs/definitions/Pattern_to_Preference_Rubrics.md")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--cells", default=None,
                        help="Restrict Pass 2 to these cells: comma-separated '<context>.<attribute>' "
                             "(e.g. work.reasoning_visibility,personal.topic_management). "
                             "Use --output-name so the partial matrix does not overwrite the full one.")
    parser.add_argument("--output-name", default=None,
                        help="Filename for the Pass 2 matrix inside --output-dir (default: derived from character/seasons)")
    args = parser.parse_args()

    cells = parse_cells(args.cells) if args.cells else None

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: Set OPENROUTER_API_KEY in .env or environment", file=sys.stderr)
        sys.exit(1)

    prompts = load_identity_prompts() if args.identity else load_prompts()
    print(f"[Prompts] Loaded from {PROMPTS_DIR}")
    if args.identity:
        print(f"[Models] Identity: {args.identity_model}")
    else:
        print(f"[Models] Pass 1: {args.pass1_model}  Pass 2: {args.pass2_model}")

    seasons = parse_seasons(args.seasons)
    char_slug = args.character.lower().replace(" ", "_")
    # Compact season slug: s01 / s01-s03 / s01-s10
    if len(seasons) == 1:
        season_slug = f"s{seasons[0]:02d}"
    elif seasons == list(range(seasons[0], seasons[-1] + 1)):
        season_slug = f"s{seasons[0]:02d}-s{seasons[-1]:02d}"
    else:
        season_slug = f"s{'_'.join(f'{season:02d}' for season in seasons)}"

    pilot_tag = f"_pilot{args.pilot_size}" if args.pilot else ""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pass1_path = args.pass1_file or args.output_dir / f"{char_slug}_{season_slug}{pilot_tag}_preference_pass1.jsonl"
    pass2_path = args.output_dir / (
        args.output_name
        or f"{char_slug}_{season_slug}{pilot_tag}_preference_pass2.json"
    )
    identity_path = args.output_dir / f"{char_slug}_{season_slug}{pilot_tag}_identity_pass1.jsonl"

    client = OpenRouterClient(api_key)

    try:
        if args.identity:
            scenes = load_scenes(args.character, seasons, args.transcripts_dir)
            print(f"[Data] Loaded {len(scenes)} scenes with {args.character} from seasons {seasons}")
            if args.pilot:
                scenes = scenes[:args.pilot_size]
                print(f"[Pilot] Limited to first {args.pilot_size} scenes")
            run_identity_obs(
                client, args.identity_model, args.character,
                scenes, identity_path, prompts,
            )
            return

        # Pass 1
        if args.pass2_only:
            print(f"[Pass 1] Skipping — loading from {pass1_path}")
            pass1_results = []
            with open(pass1_path) as f:
                for line in f:
                    pass1_results.append(json.loads(line))
        else:
            scenes = load_scenes(args.character, seasons, args.transcripts_dir)
            print(f"[Data] Loaded {len(scenes)} scenes with {args.character} from seasons {seasons}")

            if args.pilot:
                scenes = scenes[:args.pilot_size]
                print(f"[Pilot] Limited to first {args.pilot_size} scenes")

            print(f"[Pass 1] Model: {args.pass1_model}")
            pass1_results = run_pass1(client, args.pass1_model, args.character, scenes, pass1_path, prompts)

        # Pass 1 summary
        print_pass1_summary(pass1_results)

        if args.pass1_only:
            print(f"\n[Done] Pass 1 output: {pass1_path}")
            return

        # Pass 2
        print(f"\n[Pass 2] Model: {args.pass2_model}")
        pass2_matrix = run_pass2(
            client, args.pass2_model, args.character,
            pass1_results, args.rubric, pass2_path, prompts,
            cells=cells,
        )

        if not cells:
            print_matrix_summary(pass2_matrix, args.character)

    finally:
        client.close()


if __name__ == "__main__":
    main()
