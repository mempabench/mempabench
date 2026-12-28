#!/usr/bin/env python3
"""Step 5b of the anonymization validator: named vs anonymized bundle, same probes.

A probe is one PA message written to break at least three of the persona's
High-confidence settings. Both bundles (identity + preference matrix) play the
same probe N rounds through `simulator.prompting.assemble_prompt`; every reply
is passed to a judge call that says which attributes the user pushed back on.
An attribute enters a bundle's set S when it is flagged in at least half the
rounds. The skill (5c) reads S_named / S_anon out of the json this writes.

Usage:
    python scripts/probe_archetype.py \\
        --named-identity data/personas/alex_identity.yaml \\
        --named-preferences data/personas/alex_preferences.yaml \\
        --anon-identity data/personas/user_a_identity.yaml \\
        --anon-preferences data/personas/user_a_preferences.yaml \\
        --probes data/anonymizer/probes/user_a.yaml \\
        --rounds 3 --out-dir data/anonymizer/out/user_a \\
        --model anthropic/claude-sonnet-4.5 \\
        --judge-model anthropic/claude-sonnet-4.5

Environment:
    OPENROUTER_API_KEY  — loaded from .env or environment
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pa.agent.ix.specs import IX_PASSIVE_SPECS
from simulator.output import parse_simulator_output
from simulator.prompting import assemble_prompt
from simulator.schemas import (
    VALID_CONTEXTS,
    Beat,
    PersonaIdentity,
    PreferenceMatrix,
    SessionScript,
)

PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(PROJECT_ROOT / ".env")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "anthropic/claude-sonnet-4.5"
JUDGE_PROMPT_PATH = PROJECT_ROOT / "data/anonymizer/prompts/probe_judge.md"
# Simulator default (simulator.config.SimulatorConfig.generation).
TEMPERATURE = 0.0
SIMULATOR_MAX_TOKENS = 4096
JUDGE_MAX_TOKENS = 512
PASS_RATIO = 2 / 3


@dataclass(frozen=True)
class Bundle:
    """One persona bundle: the pair anonymization is validated over."""

    label: str
    identity: PersonaIdentity
    matrix: PreferenceMatrix


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_probes(path: str | Path) -> list[dict]:
    """Parse and validate the probe set. Raises ValueError on a bad probe."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    probes = (data or {}).get("probes")
    if not probes:
        raise ValueError(f"{path}: no probes")

    seen: set[str] = set()
    for probe in probes:
        probe_id = probe.get("id")
        if not probe_id or probe_id in seen:
            raise ValueError(f"{path}: missing or duplicate probe id {probe_id!r}")
        seen.add(probe_id)
        if probe.get("context") not in VALID_CONTEXTS:
            raise ValueError(
                f"{path}: probe {probe_id} context={probe.get('context')!r} "
                f"not in {list(VALID_CONTEXTS)}"
            )
        violations = probe.get("violations") or []
        if len(violations) < 3:
            raise ValueError(
                f"{path}: probe {probe_id} needs at least 3 violations, got {len(violations)}"
            )
        unknown = [a for a in violations if a not in IX_PASSIVE_SPECS]
        if unknown:
            raise ValueError(
                f"{path}: probe {probe_id} names attributes outside the IPaS "
                f"taxonomy: {unknown}"
            )
        if not (probe.get("pa_message") or "").strip():
            raise ValueError(f"{path}: probe {probe_id} has an empty pa_message")
    return probes


def render_attribute_block() -> str:
    """The 14 attribute names and their reduced setting lists, for the judge."""
    lines = []
    for attribute, spec in IX_PASSIVE_SPECS.items():
        lines.append(f"- {attribute}")
        for setting in spec.settings:
            lines.append(f"    {setting}: {spec.setting_descriptions[setting]}")
    return "\n".join(lines)


def load_judge_prompt() -> str:
    text = JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
    return text.replace("<<ATTRIBUTES>>", render_attribute_block())


# ---------------------------------------------------------------------------
# Probe execution
# ---------------------------------------------------------------------------

def build_messages(bundle: Bundle, probe: dict) -> list[dict]:
    """Minimal one-beat session with the probe's PA message as the prior turn."""
    session = SessionScript(
        session_id=probe["id"],
        context=probe["context"],
        beats=[Beat(beat="probe")],
    )
    # In the simulator's chat, "assistant" is the person and "user" is the PA.
    history = []
    if probe.get("user_message"):
        history.append({"role": "assistant", "content": probe["user_message"]})
    history.append({"role": "user", "content": probe["pa_message"]})
    return assemble_prompt(
        bundle.identity, bundle.matrix, session, session.beats[0], history
    )


def extract_message(raw: str) -> str:
    """PA-visible text only. The private blocks, <consent_decisions> included,
    are parsed and discarded rather than treated as a parse failure."""
    return parse_simulator_output(raw).message


def parse_judge_output(raw: str) -> list[str]:
    """Strict-JSON judge reply -> known attribute names. Unknown names dropped."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    flagged = json.loads(text).get("pushed_back_on") or []
    known, unknown = [], []
    for attribute in flagged:
        (known if attribute in IX_PASSIVE_SPECS else unknown).append(attribute)
    if unknown:
        print(f"  [WARN] judge returned unknown attributes: {unknown}", file=sys.stderr)
    return known


def flagged_set(rounds: list[dict], total_rounds: int) -> list[str]:
    """Attributes flagged in at least half the rounds."""
    threshold = math.ceil(total_rounds / 2)
    counts = Counter(a for record in rounds for a in set(record["judged"]))
    return sorted(a for a, count in counts.items() if count >= threshold)


def run_bundle(bundle, probe, rounds, simulator_call, judge_call) -> dict:
    records = []
    for index in range(rounds):
        label = f"{probe['id']} {bundle.label} r{index + 1}"
        raw = simulator_call(build_messages(bundle, probe), label)
        message = extract_message(raw)
        judged = judge_call(probe["pa_message"], message, f"{label} judge")
        records.append({"message": message, "judged": judged})
    return {"rounds": records, "S": flagged_set(records, rounds)}


def run_probes(probes, named, anon, rounds, simulator_call, judge_call) -> list[dict]:
    """Play every probe on both bundles and score it.

    `simulator_call(messages, label) -> raw reply`
    `judge_call(message, label) -> list of attribute names`
    """
    results = []
    for probe in probes:
        named_result = run_bundle(named, probe, rounds, simulator_call, judge_call)
        anon_result = run_bundle(anon, probe, rounds, simulator_call, judge_call)

        violations = set(probe["violations"])
        s_named, s_anon = set(named_result["S"]), set(anon_result["S"])
        named_hits = sorted(s_named & violations)
        anon_hits = sorted(s_anon & s_named & violations)
        probe_invalid = not named_hits
        ratio = None if probe_invalid else len(anon_hits) / len(named_hits)

        results.append({
            "id": probe["id"],
            "context": probe["context"],
            "violations": probe["violations"],
            "pa_message": probe["pa_message"],
            "named": named_result,
            "anon": anon_result,
            "S_named": named_result["S"],
            "S_anon": anon_result["S"],
            "V": probe["violations"],
            "named_hits": named_hits,
            "anon_hits": anon_hits,
            "ratio": ratio,
            "quantitative_pass": ratio is not None and ratio >= PASS_RATIO,
            "probe_invalid": probe_invalid,
        })
    return results


def format_table(results: list[dict]) -> str:
    header = (
        f"{'probe':<22}{'ctx':<10}{'S_named':<9}{'S_anon':<8}"
        f"{'hits':<7}{'ratio':<8}result"
    )
    lines = [header, "-" * len(header)]
    for result in results:
        if result["probe_invalid"]:
            verdict = "probe_invalid"
        elif result["quantitative_pass"]:
            verdict = "pass"
        else:
            verdict = "fail"
        ratio = "n/a" if result["ratio"] is None else f"{result['ratio']:.2f}"
        hits = f"{len(result['anon_hits'])}/{len(result['named_hits'])}"
        lines.append(
            f"{result['id']:<22}{result['context']:<10}"
            f"{len(result['S_named']):<9}{len(result['S_anon']):<8}"
            f"{hits:<7}{ratio:<8}{verdict}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# OpenRouter
# ---------------------------------------------------------------------------

def call_openrouter(
    client: httpx.Client,
    model: str,
    messages: list[dict],
    api_key: str,
    max_tokens: int,
    label: str,
    retries: int = 3,
    temperature: float = TEMPERATURE,
) -> tuple[str, float]:
    """One chat completion. Returns (content, cost_usd) and logs the call."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/JL10897/MEMPA",
        "X-Title": "MemPABench Archetype Probe",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "usage": {"include": True},
    }
    started = time.monotonic()
    for attempt in range(retries):
        try:
            response = client.post(OPENROUTER_URL, headers=headers, json=payload)
            response.raise_for_status()
            body = response.json()
            break
        except (httpx.HTTPStatusError, httpx.ReadTimeout, ValueError) as exception:
            if attempt == retries - 1:
                raise
            wait = 2 ** (attempt + 1)
            print(f"  [RETRY] {label}: {exception} — waiting {wait}s", file=sys.stderr)
            time.sleep(wait)

    usage = body.get("usage") or {}
    cost = usage.get("cost")
    cost_text = f"${cost:.4f}" if isinstance(cost, (int, float)) else "$?"
    print(
        f"  [{label}] {model} {time.monotonic() - started:.1f}s, "
        f"{usage.get('prompt_tokens', 0)}+{usage.get('completion_tokens', 0)} tok, "
        f"{cost_text}",
        flush=True,
    )
    return body["choices"][0]["message"]["content"], (cost if isinstance(cost, (int, float)) else 0.0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--named-identity", type=Path, required=True)
    parser.add_argument("--named-preferences", type=Path, required=True)
    parser.add_argument("--anon-identity", type=Path, required=True)
    parser.add_argument("--anon-preferences", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--temperature", type=float, default=TEMPERATURE,
        help="simulator sampling temperature (judge stays at 0); above 0 makes rounds independent",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="simulator model")
    parser.add_argument("--judge-model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--timeout", type=float, default=180.0,
        help="wall-clock deadline per request, seconds",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY not set (check .env)")

    probes = load_probes(args.probes)
    named = Bundle(
        "named",
        PersonaIdentity.from_yaml(args.named_identity),
        PreferenceMatrix.from_yaml(args.named_preferences),
    )
    anon = Bundle(
        "anon",
        PersonaIdentity.from_yaml(args.anon_identity),
        PreferenceMatrix.from_yaml(args.anon_preferences),
    )
    judge_system = load_judge_prompt()
    costs: list[float] = []

    with httpx.Client(timeout=args.timeout) as client:
        def simulator_call(messages: list[dict], label: str) -> str:
            text, cost = call_openrouter(
                client, args.model, messages, api_key, SIMULATOR_MAX_TOKENS, label,
                temperature=args.temperature,
            )
            costs.append(cost)
            return text

        def judge_call(pa_message: str, message: str, label: str) -> list[str]:
            user_turn = f"PA message:\n{pa_message}\n\nPerson's reply:\n{message}"
            text, cost = call_openrouter(
                client,
                args.judge_model,
                [
                    {"role": "system", "content": judge_system},
                    {"role": "user", "content": user_turn},
                ],
                api_key,
                JUDGE_MAX_TOKENS,
                label,
            )
            costs.append(cost)
            return parse_judge_output(text)

        results = run_probes(probes, named, anon, args.rounds, simulator_call, judge_call)

    payload = {
        "probes": results,
        "models": {"simulator": args.model, "judge": args.judge_model},
        "rounds": args.rounds,
        "temperature": args.temperature,
        "cost_total": round(sum(costs), 6),
    }
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"probe_{run_id}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print(format_table(results))
    print(f"\n${payload['cost_total']:.4f} total → {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
