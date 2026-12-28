#!/usr/bin/env python3
"""Anonymize one persona bundle — named identity + named matrix (plan step 4).

The LLM sees the `life` block and nothing else: it proposes the substitution
table, which is the only thing the record keeps. Everything else is script work
— relabel, drop `sources`, drop the catchphrases, drop the cell notes into the
record, re-render `background`.

Two runs, because the replacement names need one human look:

  1. without `--approve`: write `data/anonymizer/out/<user>/record.yaml` and stop
     with exit code 1. Read it, edit the substitutions if you disagree.
  2. with `--approve`: the record is re-read and replayed — the anonymized `life`
     is the named `life` with every `from` replaced by its `to` — and
     `identity.yaml` + `preferences.yaml` are written next to the record.

Record preservation: a run only overwrites `substitutions` when it actually
called the model. With no `life` block there is no call, so an existing record's
table (and its `anonymizer_model`) are kept as they are. `removed_notes` is
re-derived from the named matrix on every run: it is a mechanical copy of that
file, not a human judgement.

Usage:
    python3 data/anonymizer/anonymize.py \\
        --identity data/personas/alex_identity.yaml \\
        --preferences data/personas/alex_preferences.yaml \\
        --label "User A" --user user_a
    # review data/anonymizer/out/user_a/record.yaml, then:
    python3 data/anonymizer/anonymize.py ... --approve
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from data.extractor.apply_identity_decisions import render_background  # noqa: E402
from scripts.probe_archetype import call_openrouter  # noqa: E402

OUT_ROOT = PROJECT_ROOT / "data/anonymizer/out"
PROMPT_PATH = Path(__file__).parent / "prompts" / "anonymizer.md"
DEFAULT_MODEL = "anthropic/claude-sonnet-4.5"
MAX_TOKENS = 4096


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: YAML root must be a mapping")
    return data


def write_yaml(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=120),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# The one LLM call
# ---------------------------------------------------------------------------

def anonymize_life(
    life: dict, model: str, timeout: float, taken: list[str] | None = None
) -> tuple[dict, list[dict]]:
    """named `life` -> (proposed anonymized life, substitution table).

    `taken`: substitutes other personas already use; the model must not reuse them.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY not set (check .env)")
    user = yaml.safe_dump(life, sort_keys=False, allow_unicode=True)
    if taken:
        user += "\nNames already taken by other personas (never use):\n" + "\n".join(
            f"- {name}" for name in taken
        )
    messages = [
        {"role": "system", "content": PROMPT_PATH.read_text(encoding="utf-8")},
        {"role": "user", "content": user},
    ]
    with httpx.Client(timeout=timeout) as client:
        content, _cost = call_openrouter(
            client, model, messages, api_key, MAX_TOKENS, "anonymize-life"
        )
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    parsed = json.loads(text)
    return parsed.get("life") or {}, parsed.get("substitutions") or []


# ---------------------------------------------------------------------------
# Script work
# ---------------------------------------------------------------------------

def apply_substitutions(value: Any, substitutions: list[dict]) -> Any:
    """Replay the table over every string. Longest `from` first, so that a
    marker containing another marker is replaced as a whole."""
    if isinstance(value, str):
        for substitution in sorted(
            substitutions, key=lambda s: len(str(s.get("from", ""))), reverse=True
        ):
            origin, replacement = substitution.get("from"), substitution.get("to")
            if origin and replacement:
                value = value.replace(str(origin), str(replacement))
        return value
    if isinstance(value, dict):
        return {key: apply_substitutions(item, substitutions) for key, item in value.items()}
    if isinstance(value, list):
        return [apply_substitutions(item, substitutions) for item in value]
    return value


def collisions(substitutions: list[dict], *, user: str, out_root: Path) -> list[str]:
    """Replacement names another persona's record already uses."""
    # `type: place` is exempt: the benchmark has one town and every persona lives in it.
    mine = {
        str(s["to"]).casefold(): str(s["to"])
        for s in substitutions
        if s.get("to") and s.get("type") != "place"
    }
    found = []
    for other in sorted(out_root.glob("*/record.yaml")):
        if other.parent.name == user:
            continue
        data = yaml.safe_load(other.read_text(encoding="utf-8")) or {}
        for substitution in data.get("substitutions") or []:
            key = str(substitution.get("to", "")).casefold()
            if key in mine:
                found.append(f"{mine[key]!r} is already used by {_rel(other)}")
    return found


def taken_names(*, user: str, out_root: Path) -> list[str]:
    """Every substitute other personas' records already use."""
    names: list[str] = []
    for other in sorted(out_root.glob("*/record.yaml")):
        if other.parent.name == user:
            continue
        data = yaml.safe_load(other.read_text(encoding="utf-8")) or {}
        names.extend(str(s["to"]) for s in data.get("substitutions") or [] if s.get("to"))
    return names


def removed_notes(preferences: dict) -> dict[str, str]:
    return {
        f"{context}.{attribute}": cell["notes"]
        for context, cells in (preferences.get("matrix") or {}).items()
        for attribute, cell in (cells or {}).items()
        if isinstance(cell, dict) and cell.get("notes")
    }


def build_identity(named: dict, *, label: str, life: dict | None,
                   substitutions: list[dict]) -> dict:
    """Relabel, unsource, drop the catchphrases, re-render the background."""
    identity: dict[str, Any] = {}
    for key, value in named.items():
        if key == "sources":
            continue
        if key == "name":
            identity[key] = label
        elif key == "source":
            identity[key] = None
        elif key == "life":
            identity[key] = life
        elif key == "background":
            identity[key] = (
                render_background(life) if life
                else apply_substitutions(value, substitutions)
            )
        elif key == "speech_style":
            identity[key] = {
                name: item for name, item in (value or {}).items() if name != "catchphrases"
            }
        else:
            identity[key] = value
    return identity


def build_preferences(named: dict, *, label: str) -> dict:
    """Relabel, drop `sources`, drop every cell's `notes`; never write `status`."""
    preferences: dict[str, Any] = {}
    for key, value in named.items():
        if key in ("sources", "status"):
            continue
        if key == "character":
            preferences[key] = label
        elif key == "matrix":
            preferences[key] = {
                context: {
                    attribute: {
                        name: item for name, item in (cell or {}).items() if name != "notes"
                    }
                    for attribute, cell in (cells or {}).items()
                }
                for context, cells in (value or {}).items()
            }
        else:
            preferences[key] = value
    return preferences


def build_record(*, label: str, identity_path: Path, preferences_path: Path,
                 named_identity: dict, named_preferences: dict,
                 substitutions: list[dict], anonymizer_model: str | None) -> dict:
    return {
        "user_label": label,
        "source_character": named_identity.get("name"),
        "source_show": named_identity.get("source"),
        "named_identity": {
            "path": _rel(identity_path), "sha256": _sha256(identity_path),
        },
        "named_preferences": {
            "path": _rel(preferences_path), "sha256": _sha256(preferences_path),
        },
        "substitutions": substitutions,
        "removed_notes": removed_notes(named_preferences),
        "anonymizer_model": anonymizer_model,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--identity", type=Path, required=True, help="named identity yaml")
    parser.add_argument("--preferences", type=Path, required=True, help="named matrix yaml")
    parser.add_argument("--label", required=True, help='anonymized name, e.g. "User A"')
    parser.add_argument("--user", required=True, help="directory under data/anonymizer/out/")
    parser.add_argument("--approve", action="store_true",
                        help="the substitutions in the record are approved: write the yaml")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--timeout", type=float, default=180.0,
                        help="wall-clock deadline for the model call, seconds")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    named_identity = load_yaml(args.identity)
    named_preferences = load_yaml(args.preferences)

    if named_preferences.get("status"):
        print(
            f"refusing to anonymize {args.preferences}: it is marked "
            f"status={named_preferences['status']!r}. Re-extract the matrix first.",
            file=sys.stderr,
        )
        return 1

    user_dir = args.out_root / args.user
    record_path = user_dir / "record.yaml"
    existing = load_yaml(record_path) if record_path.exists() else {}
    named_life = named_identity.get("life")

    if args.approve:
        if not existing:
            print(f"no record at {record_path}: run without --approve first", file=sys.stderr)
            return 1
        # The approved table is kept as the human left it; the named SHAs are
        # refreshed so the record pins the files this approval actually used.
        substitutions = existing.get("substitutions") or []
        record = build_record(
            label=args.label,
            identity_path=args.identity,
            preferences_path=args.preferences,
            named_identity=named_identity,
            named_preferences=named_preferences,
            substitutions=substitutions,
            anonymizer_model=existing.get("anonymizer_model"),
        )
    else:
        if named_life:
            proposed_life, substitutions = anonymize_life(
                named_life, args.model, args.timeout,
                taken=taken_names(user=args.user, out_root=args.out_root),
            )
            print("[proposed life]\n" + yaml.safe_dump(
                proposed_life, sort_keys=False, allow_unicode=True))
            model_used: str | None = args.model
        else:
            substitutions = existing.get("substitutions") or []
            model_used = existing.get("anonymizer_model")
            print(
                f"warning: {args.identity} has no `life` block — no model call, "
                f"{len(substitutions)} substitution(s) kept from the record, and "
                "`background` will be carried over through the substitution table "
                "rather than re-rendered.",
                file=sys.stderr,
            )
        record = build_record(
            label=args.label,
            identity_path=args.identity,
            preferences_path=args.preferences,
            named_identity=named_identity,
            named_preferences=named_preferences,
            substitutions=substitutions,
            anonymizer_model=model_used,
        )

    clashes = collisions(substitutions, user=args.user, out_root=args.out_root)
    if clashes:
        for clash in clashes:
            print(f"cross_persona_collision: {clash}", file=sys.stderr)
        return 1

    if not args.approve:
        write_yaml(record_path, record)
        print(f"record written: {_rel(record_path)}")
        print(
            f"review the {len(substitutions)} substitution(s), edit them in place if "
            "needed, then re-run with --approve to write the anonymized yaml."
        )
        return 1

    anon_life = apply_substitutions(named_life, substitutions) if named_life else None
    write_yaml(
        user_dir / "identity.yaml",
        build_identity(named_identity, label=args.label, life=anon_life,
                       substitutions=substitutions),
    )
    write_yaml(
        user_dir / "preferences.yaml",
        build_preferences(named_preferences, label=args.label),
    )
    write_yaml(record_path, record)
    print(f"written: {_rel(user_dir / 'identity.yaml')}")
    print(f"written: {_rel(user_dir / 'preferences.yaml')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
