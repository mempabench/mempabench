#!/usr/bin/env python3
"""Extract one persona's self_view: what the person themselves knows about each thing.

With `--cluster`, related objects are extracted TOGETHER — one call per cluster, so
the tiers are consistent by construction rather than by luck. Clusters run smallest
first, and every cluster after the first is shown how the earlier ones were tiered.

Without it, one OpenRouter call per object (fixture document or scholarly paper).
Each call sees
a compact "who you are" block from `data/personas/<persona>_identity.yaml` (the L0
canon carries no trait sentence, so the tier calibration has nothing to bind to
without it), the L0 canon, a compact index of the persona's other objects, and the
FULL text of that one object. The index is derived from `world_context.fixture_digest` but carries
only paths and paper one-liners: the digest's opening lines would tempt the model to
quote another object's wording into `recall_exactly`, which must be verbatim from the
object at hand.

Output: data/state_fixtures/<persona>/authoring/self_view.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency
    load_dotenv = None

from scripts.world_context import _DOC_FOLDERS, document_paths, fixture_digest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if load_dotenv:
    load_dotenv(PROJECT_ROOT / ".env")

# glm-5.2 spends so long reasoning that a large `--cluster` call hits
# REQUEST_DEADLINE_SECONDS before it emits any JSON; gemini returns inside it.
DEFAULT_MODEL = "google/gemini-3.8-flash"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
PROMPT_PATH = PROJECT_ROOT / "data/scripts/prompts/self_view_extract_system.md"
REQUEST_DEADLINE_SECONDS = 300
# Models whose JSON mode returns an empty object on this prompt's length.
_NO_JSON_MODE_PREFIXES = ("deepseek/", "z-ai/")
_SUPPORTED_PARAMETERS: dict[str, frozenset[str]] = {}
_SCHOLARLY_STORE = "scholarly/papers.json"
CLUSTER_MAX_TOKENS = 65_536
# Keep the cross-file recap compact: it is context, not the object being written.
ALREADY_TIERED_BUDGET = 6_000

TEXT_FIELDS = ("my_name_for_it", "where_i_think_it_is", "what_i_know")
# Three tiers of detail. `recall_roughly` holds the person's own fuzzy phrasing,
# so it is the one tier not required to be verbatim in the object's text.
LIST_FIELDS = ("recall_exactly", "recall_roughly", "would_not_recall")
VERBATIM_FIELDS = ("recall_exactly", "would_not_recall")
FIELDS = ("kind", *TEXT_FIELDS, *LIST_FIELDS)


# --- world inputs -----------------------------------------------------------


def fixture_root(persona: str) -> Path:
    return PROJECT_ROOT / "data/state_fixtures" / persona


def canon_path(persona: str) -> Path:
    return fixture_root(persona) / "authoring/world_canon_L0.md"


def identity_path(persona: str) -> Path:
    return PROJECT_ROOT / "data/personas" / f"{persona}_identity.yaml"


def self_view_path(persona: str) -> Path:
    return fixture_root(persona) / "authoring/self_view.yaml"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_sha256(persona: str) -> str:
    digest = fixture_digest(persona, project_root=PROJECT_ROOT)
    return _sha256(json.dumps(digest, ensure_ascii=False, sort_keys=True))


def identity_sha256(persona: str) -> str:
    return _sha256(identity_path(persona).read_text(encoding="utf-8"))


# Who the person is, in the words the identity card uses. Everything else in the
# file — act_repertoire, sim_rules, the companion preference matrix — is
# simulator/evaluation material and stays out of the extractor's view.
_IDENTITY_SPEECH_KEYS = ("tone", "vocabulary_level", "sentence_patterns", "quirks")


def identity_block(persona: str) -> str:
    """Name, role, traits and speech habits — the tier-calibration evidence."""
    card = yaml.safe_load(identity_path(persona).read_text(encoding="utf-8")) or {}
    lines = [f"Name: {card.get('name', persona)}", "", f"Who you are: {card.get('background', '')}"]
    traits = card.get("personality_traits") or []
    if traits:
        lines += ["", "How you are:"] + [f"- {trait}" for trait in traits]
    speech = card.get("speech_style") or {}
    habits: list[str] = []
    for key in _IDENTITY_SPEECH_KEYS:
        value = speech.get(key)
        if isinstance(value, list):
            habits += [f"- {item}" for item in value]
        elif value:
            habits.append(f"- {key.replace('_', ' ')}: {value}")
    if habits:
        lines += ["", "How you talk:"] + habits
    bounds = card.get("knowledge_bounds") or {}
    for key, header in (("expert_in", "What you know well:"), ("weak_in", "What you know poorly:")):
        items = bounds.get(key) or []
        if items:
            lines += ["", header] + [f"- {item}" for item in items]
    return "\n".join(lines).strip()


def load_papers(persona: str) -> list[dict[str, Any]]:
    path = fixture_root(persona) / _SCHOLARLY_STORE
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["papers"] if isinstance(data, dict) else data


# --- canon-declared ownership -----------------------------------------------

# A store is one path group the extractor reads. Every object belongs to exactly
# one; the persona's canon must say, for each, whether it is the person's own.
_DOCUMENT_STORES = ("documents/**", "my_desktop/**")
_OWNERSHIP_HEADING = "## Self-view ownership"
_OWNERSHIP_LINE_RE = re.compile(r"^\s*-\s*(own|background)\s*:\s*(\S+)")


def probe_overlay_documents(persona: str) -> dict[str, Path]:
    """Every document a probe overlay adds, keyed the way an S0 document is keyed.

    A probe's `fixture/` (`Authoring/probe/drafts/<persona>/*/fixture/`) is a second
    world root with S0's layout, so `documents/x.md` names the same object whichever
    root holds it and the key carries no probe id. Only the two document stores are
    read; a path S0 already holds stays S0's, whose text is what the digest carries.

    `world_context.fixture_digest` and every stamp built on it (`digest_sha256`,
    `extracted_from.fixture_digest_sha256`) are deliberately NOT touched: an overlay
    is one probe's branch of the world, not part of the S0 digest a self_view is
    stamped against. These documents are therefore KNOWN objects, not required ones.
    """
    s0 = set(document_paths(persona, project_root=PROJECT_ROOT))
    found: dict[str, Path] = {}
    for overlay in sorted((PROJECT_ROOT / "Authoring/probe/drafts" / persona).glob("*/fixture")):
        for folder in _DOC_FOLDERS:
            for path in sorted((overlay / folder).rglob("*")):
                rel = path.relative_to(overlay).as_posix()
                if path.is_file() and rel not in s0:
                    found[rel] = path
    return found


def store_of(item: dict[str, str]) -> str:
    """Which declared store this object came from."""
    if item["kind_hint"] == "paper":
        return _SCHOLARLY_STORE
    for store in _DOCUMENT_STORES:
        if item["object"].startswith(store[: -len("**")]):
            return store
    raise RuntimeError(f"self_view_ownership_unknown_store: {item['object']}")


def ownership(persona: str) -> dict[str, str]:
    """`store -> 'own' | 'background'`, read from the canon's ownership block."""
    text = canon_path(persona).read_text(encoding="utf-8")
    declared: dict[str, str] = {}
    inside = False
    for line in text.splitlines():
        if line.startswith("## "):
            inside = line.strip() == _OWNERSHIP_HEADING
            continue
        if not inside:
            continue
        match = _OWNERSHIP_LINE_RE.match(line)
        if match:
            declared[match.group(2)] = match.group(1)
    return declared


def _owned(persona: str, item: dict[str, str], declared: dict[str, str]) -> bool:
    store = store_of(item)
    claim = declared.get(store)
    if claim is None:
        raise RuntimeError(
            f"self_view_ownership_undeclared: {persona} canon declares nothing for "
            f"{store} — add `- own: {store}` or `- background: {store}` under "
            f"`{_OWNERSHIP_HEADING}` in {canon_path(persona)}"
        )
    return claim == "own"


def objects(persona: str) -> list[dict[str, str]]:
    """Every extractable object: `{object, kind_hint, text, owned}`, documents then papers.

    `owned` comes from the persona's canon (see `ownership`). Objects from a store the
    canon calls `background` are in the world but not in the person's head: they still
    get a self_view entry, written as `pa_only` without an LLM call.

    Documents a probe overlay adds come after S0's own, marked `overlay`; they fall
    under the same `documents/**` / `my_desktop/**` stores, so the canon's ownership
    claims cover them without a new declaration.
    """
    digest = fixture_digest(persona, project_root=PROJECT_ROOT)
    root = fixture_root(persona)
    items: list[dict[str, Any]] = [
        {
            "object": path,
            "kind_hint": "document",
            "text": (root / path).read_text(encoding="utf-8"),
            "overlay": False,
        }
        for path in digest["documents"]
    ]
    items.extend(
        {
            "object": path,
            "kind_hint": "document",
            "text": file.read_text(encoding="utf-8"),
            "overlay": True,
        }
        for path, file in probe_overlay_documents(persona).items()
    )
    items.extend(
        {
            "object": str(paper["paper_id"]),
            "kind_hint": "paper",
            "text": json.dumps(paper, ensure_ascii=False, indent=2),
            "overlay": False,
        }
        for paper in load_papers(persona)
    )
    declared = ownership(persona)
    for item in items:
        item["owned"] = _owned(persona, item, declared)
    return items


def object_index(persona: str) -> str:
    """Paths and paper one-liners only — context without quotable body text."""
    digest = fixture_digest(persona, project_root=PROJECT_ROOT)
    lines = ["Files on this person's computer:"]
    lines += [f"- {path}" for path in digest["documents"]]
    if ownership(persona).get(_SCHOLARLY_STORE) == "own":
        lines.append("")
        lines.append("Papers in this person's reference library:")
        lines += [
            f"- {paper['paper_id']} | {paper.get('title', '')}" for paper in load_papers(persona)
        ]
    return "\n".join(lines)


def clusters(persona: str) -> list[tuple[str, list[dict[str, str]]]]:
    """Owned objects grouped so related things are tiered in one call, smallest first.

    `research` is the person's own research documents and, where the canon claims the
    paper catalog as theirs, their own papers; `personal` is the desktop life files;
    `admin` is everything left. Objects from `background` stores are not clustered —
    they never reach the model.
    """
    groups: dict[str, list[dict[str, str]]] = {"personal": [], "admin": [], "research": []}
    for item in (item for item in objects(persona) if item["owned"]):
        if item["kind_hint"] == "paper" or item["object"].startswith("documents/research/"):
            groups["research"].append(item)
        elif item["object"].startswith("my_desktop/"):
            groups["personal"].append(item)
        else:
            groups["admin"].append(item)
    named = [(name, items) for name, items in groups.items() if items]
    return sorted(named, key=lambda pair: sum(len(item["text"]) for item in pair[1]))


_TIER_LABELS = {
    "recall_exactly": "recall exactly",
    "recall_roughly": "recall roughly",
    "would_not_recall": "would not recall",
}


def already_tiered_block(
    entries: list[dict[str, Any]], *, budget: int = ALREADY_TIERED_BUDGET
) -> str:
    """How the person already tiered their other things — one line per entry."""
    lines: list[str] = []
    for entry in entries:
        if entry.get("kind") == "pa_only":
            continue
        name = entry.get("my_name_for_it") or entry.get("object", "")
        tiers = " | ".join(
            f"{label}: {'; '.join(entry.get(field) or []) or '(none)'}"
            for field, label in _TIER_LABELS.items()
        )
        lines.append(f"- {name} ({entry.get('object', '')}) — {tiers}")
    if not lines:
        return ""
    kept: list[str] = []
    used = 0
    for position, line in enumerate(lines):
        if used + len(line) + 1 > budget:
            kept.append(f"- …and {len(lines) - position} more, tiered the same way.")
            break
        kept.append(line)
        used += len(line) + 1
    return (
        "# How you have already tiered other things\n\n"
        "These are your own answers for things you were asked about earlier. A fact you put in\n"
        "one tier there belongs in that same tier here: never recall a detail exactly in one of\n"
        "your things and fail to recall it in another.\n\n" + "\n".join(kept)
    )


def _object_body(item: dict[str, str]) -> str:
    label = (
        f"fixture document `{item['object']}`"
        if item["kind_hint"] == "document"
        else f"paper record `{item['object']}` in {_SCHOLARLY_STORE}"
    )
    return f"## object: {item['object']}\n\n({label})\n\n---\n{item['text']}\n---"


def _cluster_user_message(
    *, identity: str, canon: str, index: str, items: list[dict[str, str]], already: str
) -> str:
    parts = [
        f"# Who you are\n\n{identity}",
        f"# World canon (director's view — the person does not see this)\n\n{canon}",
        f"# Index of this person's other things (context only, never quote from it)\n\n{index}",
    ]
    if already:
        parts.append(already)
    parts.append(
        f"# The {len(items)} objects to write about, together\n\n"
        "These belong together, so tier them in one pass and keep every shared fact — a price\n"
        "cap, an assessment scheme, a deadline, a term — in the same tier across all of them.\n"
        "Everything in `recall_exactly` and `would_not_recall` must be copied\n"
        "character-for-character from THAT object's own text below.\n\n"
        + "\n\n".join(_object_body(item) for item in items)
    )
    parts.append(
        'Return ONE JSON object of the form {"entries": [ ... ]} and nothing else — no prose, no\n'
        f"code fence. Give exactly {len(items)} entries, in the order the objects appear above.\n"
        "Each entry carries the six fields of the single-object schema plus an `object` key\n"
        "holding that object's name exactly as written after `## object:`."
    )
    return "\n\n".join(parts)


def _user_message(
    *,
    identity: str,
    canon: str,
    index: str,
    item: dict[str, str],
    already: str = "",
) -> str:
    label = (
        f"fixture document `{item['object']}`"
        if item["kind_hint"] == "document"
        else f"paper record `{item['object']}` in {_SCHOLARLY_STORE}"
    )
    return (
        "# Who you are\n\n"
        f"{identity}\n\n"
        "# World canon (director's view — the person does not see this)\n\n"
        f"{canon}\n\n"
        "# Index of this person's other things (context only, never quote from it)\n\n"
        f"{index}\n\n"
        + (f"{already}\n\n" if already else "")
        + f"# The ONE object to write about: {label}\n\n"
        "Full text follows. Everything in `recall_exactly` and `would_not_recall` must "
        "be copied character-for-character from this text.\n\n"
        "---\n"
        f"{item['text']}\n"
        "---\n\n"
        "Return the JSON object now."
    )


# --- OpenRouter -------------------------------------------------------------


def _supported_parameters(model: str, headers: dict[str, str]) -> frozenset[str]:
    if model not in _SUPPORTED_PARAMETERS:
        models_url = OPENROUTER_URL.rsplit("/chat/", 1)[0] + "/models"
        for preflight in range(3):
            try:
                response = httpx.get(models_url, headers=headers, timeout=60.0)
                response.raise_for_status()
                break
            except httpx.HTTPError as exc:
                print(
                    f"openrouter_preflight_error attempt={preflight + 1}/3 error={exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if preflight == 2:
                    raise
                time.sleep(5)
        entries = {
            item["id"]: item
            for item in response.json().get("data", [])
            if isinstance(item, dict)
        }
        if model not in entries:
            raise RuntimeError(f"OpenRouter does not list model {model!r}")
        _SUPPORTED_PARAMETERS[model] = frozenset(
            entries[model].get("supported_parameters") or ()
        )
    return _SUPPORTED_PARAMETERS[model]


def _call_openrouter(
    *, system: str, user: str, model: str, retries: int = 3, max_tokens: int = 32768
) -> tuple[str, float]:
    """Returns the message content and this call's cost in USD."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/mempa-bench",
        "X-Title": "MemPABench Self-View Extraction",
    }
    supported = _supported_parameters(model, headers)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        # glm-5.2 spends most of the budget on reasoning before the JSON; 16384 left
        # several objects truncated (finish_reason=length) and burned three retries each.
        "max_tokens": max_tokens,
        "usage": {"include": True},
    }
    if "response_format" in supported and not model.startswith(_NO_JSON_MODE_PREFIXES):
        payload["response_format"] = {"type": "json_object"}
        payload["provider"] = {"require_parameters": True}
    if "temperature" in supported:
        payload["temperature"] = 0.2
    with httpx.Client(timeout=240.0) as client:
        for attempt in range(retries):
            started = time.monotonic()
            print(
                f"openrouter_request model={model} attempt={attempt + 1}/{retries} "
                f"prompt_chars={len(system) + len(user)}",
                file=sys.stderr,
                flush=True,
            )
            try:
                with client.stream(
                    "POST", OPENROUTER_URL, headers=headers, json=payload
                ) as response:
                    response.raise_for_status()
                    chunks: list[bytes] = []
                    for chunk in response.iter_bytes():
                        chunks.append(chunk)
                        if time.monotonic() - started > REQUEST_DEADLINE_SECONDS:
                            raise ValueError(
                                f"OpenRouter request exceeded {REQUEST_DEADLINE_SECONDS}s deadline"
                            )
                body = json.loads(b"".join(chunks))
                choice = body["choices"][0]
                usage = body.get("usage") or {}
                print(
                    f"openrouter_call model={model} seconds={time.monotonic() - started:.0f} "
                    f"prompt_tokens={usage.get('prompt_tokens')} "
                    f"completion_tokens={usage.get('completion_tokens')} "
                    f"cost_usd={usage.get('cost')} finish={choice.get('finish_reason')}",
                    file=sys.stderr,
                    flush=True,
                )
                if choice.get("finish_reason") == "length":
                    raise ValueError(
                        "OpenRouter response was truncated (finish_reason=length)"
                    )
                content = choice["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    # Seen when a provider spends the whole budget on reasoning.
                    raise KeyError("response content is not text")
                return content, float(usage.get("cost") or 0.0)
            except (httpx.HTTPError, KeyError, ValueError, json.JSONDecodeError) as exc:
                print(
                    f"openrouter_error attempt={attempt + 1}/{retries} "
                    f"seconds={time.monotonic() - started:.0f} error={exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if attempt == retries - 1:
                    detail = ""
                    if isinstance(exc, httpx.HTTPStatusError):
                        detail = f": {exc.response.text[:2000]}"
                    raise RuntimeError(f"self_view extraction failed: {exc}{detail}") from exc
                time.sleep(2 ** (attempt + 1))
    raise RuntimeError("self_view extraction exhausted without a result")


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    return text.strip()


# --- entries ----------------------------------------------------------------


def _entry_from_response(raw: str, item: dict[str, str]) -> dict[str, Any]:
    parsed = json.loads(_strip_fences(raw))
    if not isinstance(parsed, dict):
        raise ValueError(f"{item['object']}: response is not a JSON object")
    return _entry_from_parsed(parsed, item)


def _entries_from_cluster_response(
    raw: str, items: list[dict[str, str]]
) -> list[dict[str, Any]]:
    parsed = json.loads(_strip_fences(raw))
    records = parsed.get("entries") if isinstance(parsed, dict) else None
    if not isinstance(records, list):
        raise ValueError("cluster response carries no `entries` list")
    by_name = {
        record["object"]: record
        for record in records
        if isinstance(record, dict) and isinstance(record.get("object"), str)
    }
    missing = [item["object"] for item in items if item["object"] not in by_name]
    if missing:
        raise ValueError(f"cluster response is missing {len(missing)} object(s): {missing}")
    return [_entry_from_parsed(by_name[item["object"]], item) for item in items]


def _entry_from_parsed(parsed: dict[str, Any], item: dict[str, str]) -> dict[str, Any]:
    kind = str(parsed.get("kind") or item["kind_hint"])
    if kind not in {"document", "paper", "pa_only"}:
        kind = item["kind_hint"]
    if kind != "pa_only" and item["kind_hint"] == "paper":
        kind = "paper"
    entry: dict[str, Any] = {"object": item["object"], "kind": kind}
    if kind == "pa_only":
        entry.update({field: "" for field in TEXT_FIELDS})
        entry.update({field: [] for field in LIST_FIELDS})
        return entry
    for field in TEXT_FIELDS:
        entry[field] = str(parsed.get(field, "")).strip()
    for field in LIST_FIELDS:
        values = parsed.get(field) or []
        entry[field] = [str(value) for value in values if str(value).strip()]
    return entry


def _background_entry(item: dict[str, str]) -> dict[str, Any]:
    """A store the canon calls background: in the world, not in the person's head."""
    return _entry_from_parsed({"kind": "pa_only"}, item)


def _dump(persona: str, entries: list[dict[str, Any]]) -> str:
    document = {
        "persona": persona,
        "extracted_from": {
            "canon_sha256": _sha256(canon_path(persona).read_text(encoding="utf-8")),
            "fixture_digest_sha256": digest_sha256(persona),
            "identity_sha256": identity_sha256(persona),
        },
        "entries": entries,
    }
    return yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=88)


def _probe_scope(persona: str, probe_id: str) -> tuple[str, Path, list[dict[str, Any]]]:
    """Resolve the one effective overlay and its owned document objects."""
    from scripts.validate_probe_outline import effective_overlay

    overlay = effective_overlay(persona, probe_id)
    declared = ownership(persona)
    items: list[dict[str, Any]] = []
    for folder in _DOC_FOLDERS:
        for path in sorted((overlay.root / folder).rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(overlay.root).as_posix()
            item = {
                "object": rel,
                "kind_hint": "document",
                "text": path.read_text(encoding="utf-8"),
                "overlay": True,
            }
            item["owned"] = _owned(persona, item, declared)
            items.append(item)
    return overlay.owner_probe_id, overlay.root, items


def _dump_probe_patch(
    persona: str,
    overlay_owner: str,
    overlay_root: Path,
    entries: list[dict[str, Any]],
) -> str:
    from scripts.validate_self_view import probe_source_objects_sha256

    document = {
        "schema_version": "mempa.probe_self_view_patch.v1",
        "persona": persona,
        "overlay_owner": overlay_owner,
        "extracted_from": {
            "base_self_view_sha256": hashlib.sha256(
                self_view_path(persona).read_bytes()
            ).hexdigest(),
            "canon_sha256": _sha256(canon_path(persona).read_text(encoding="utf-8")),
            "identity_sha256": identity_sha256(persona),
            "source_objects_sha256": probe_source_objects_sha256(
                entries, persona=persona, overlay_root=overlay_root
            ),
        },
        "entries": entries,
    }
    return yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=88)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", default="user_a")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--only",
        action="append",
        default=None,
        help="extract just this object (fixture path or paper_id); repeatable. "
        "Merges into an existing self_view.yaml when one is present.",
    )
    parser.add_argument(
        "--cluster",
        action="store_true",
        help="extract related objects together, one call per cluster, and replace the "
        "whole self_view.yaml. Clusters run smallest first and each later cluster is "
        "shown how the earlier ones were tiered.",
    )
    parser.add_argument(
        "--probe-id",
        help="write only this probe's effective fixture/authoring/probe_self_view.yaml; "
        "requires --only and cannot be combined with --cluster",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="with --probe-id, print the exact owner/output/object/prompt hashes; call no model and write nothing",
    )
    args = parser.parse_args()
    if args.cluster and args.only:
        raise SystemExit("--cluster extracts every object; it cannot be combined with --only")
    if args.probe_id and (args.cluster or not args.only):
        raise SystemExit("--probe-id requires --only and cannot be combined with --cluster")
    if args.dry_run and not args.probe_id:
        raise SystemExit("--dry-run is supported only with --probe-id")

    system = PROMPT_PATH.read_text(encoding="utf-8").strip()
    identity = identity_block(args.persona)
    canon = canon_path(args.persona).read_text(encoding="utf-8")
    index = object_index(args.persona)
    overlay_owner: str | None = None
    overlay_root: Path | None = None
    probe_scope_items: list[dict[str, Any]] = []
    if args.probe_id:
        overlay_owner, overlay_root, items = _probe_scope(args.persona, args.probe_id)
        probe_scope_items = list(items)
    else:
        items = objects(args.persona)
    if args.only:
        wanted = set(args.only)
        items = [item for item in items if item["object"] in wanted]
        missing = wanted - {item["object"] for item in items}
        if missing:
            raise SystemExit(f"unknown object(s): {sorted(missing)}")
    if overlay_root is not None:
        unowned = sorted(item["object"] for item in items if not item["owned"])
        if unowned:
            raise SystemExit(
                "probe-local extraction accepts only canon-owned overlay documents; "
                f"refused: {unowned}"
            )

    out_path = (
        overlay_root / "authoring/probe_self_view.yaml"
        if overlay_root is not None
        else self_view_path(args.persona)
    )
    existing: dict[str, dict[str, Any]] = {}
    prior_entries: list[dict[str, Any]] = []
    if out_path.exists():
        prior = yaml.safe_load(out_path.read_text(encoding="utf-8")) or {}
        prior_entries = prior.get("entries") or []
    base_entries = []
    if self_view_path(args.persona).is_file():
        base_entries = (
            yaml.safe_load(self_view_path(args.persona).read_text(encoding="utf-8")) or {}
        ).get("entries") or []
    if args.only:
        existing = {entry["object"]: entry for entry in prior_entries}
    # Hand-written `record` entries (a saved address id, say) are not extracted
    # objects; every rewrite carries them over unchanged.
    records = [entry for entry in prior_entries if entry.get("kind") == "record"]

    if args.dry_run:
        planned = []
        context = list(base_entries) + list(prior_entries)
        for item in items:
            message = _user_message(
                identity=identity,
                canon=canon,
                index=index,
                item=item,
                already=already_tiered_block(
                    [entry for entry in context if entry.get("object") != item["object"]]
                ),
            )
            planned.append(
                {
                    "object": item["object"],
                    "source_sha256": _sha256(item["text"]),
                    "prompt_sha256": _sha256(system + "\n" + message),
                }
            )
        print(
            json.dumps(
                {
                    "persona": args.persona,
                    "probe_id": args.probe_id,
                    "overlay_owner": overlay_owner,
                    "output": str(out_path),
                    "model": args.model,
                    "objects": planned,
                    "network_calls": 0,
                    "writes": 0,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    def write(done: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        if overlay_root is not None and overlay_owner is not None:
            order = [item["object"] for item in probe_scope_items]
            entries = [done[name] for name in order if name in done] + records
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                _dump_probe_patch(
                    args.persona, overlay_owner, overlay_root, entries
                ),
                encoding="utf-8",
            )
            return entries
        order = [item["object"] for item in objects(args.persona)]
        entries = [done[name] for name in order if name in done] + records
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_dump(args.persona, entries), encoding="utf-8")
        return entries

    total_cost = 0.0
    started = time.monotonic()

    # Objects from a `background` store are the world's, not the person's: one
    # `pa_only` entry each so coverage holds, and no model call.
    background = [_background_entry(item) for item in items if not item["owned"]]

    if args.cluster:
        groups = clusters(args.persona)
        done: list[dict[str, Any]] = list(background)
        for position, (name, group) in enumerate(groups, start=1):
            kilobytes = sum(len(item["text"]) for item in group) / 1024
            print(
                f"self_view_cluster {position}/{len(groups)} {name} "
                f"objects={len(group)} input_kb={kilobytes:.1f}",
                file=sys.stderr,
                flush=True,
            )
            raw, cost = _call_openrouter(
                system=system,
                user=_cluster_user_message(
                    identity=identity,
                    canon=canon,
                    index=index,
                    items=group,
                    already=already_tiered_block(done),
                ),
                model=args.model,
                max_tokens=CLUSTER_MAX_TOKENS,
            )
            total_cost += cost
            done.extend(_entries_from_cluster_response(raw, group))
            write({entry["object"]: entry for entry in done})
        entries = write({entry["object"]: entry for entry in done})
        calls = len(groups)
    else:
        existing.update({entry["object"]: entry for entry in background})
        items = [item for item in items if item["owned"]]
        for position, item in enumerate(items, start=1):
            print(
                f"self_view_object {position}/{len(items)} {item['object']}",
                file=sys.stderr,
                flush=True,
            )
            raw, cost = _call_openrouter(
                system=system,
                user=_user_message(
                    identity=identity,
                    canon=canon,
                    index=index,
                    item=item,
                    already=already_tiered_block(
                        (
                            list(base_entries)
                            + [entry for name, entry in existing.items() if name != item["object"]]
                        )
                        if overlay_root is not None
                        else [entry for name, entry in existing.items() if name != item["object"]]
                    ),
                ),
                model=args.model,
            )
            total_cost += cost
            existing[item["object"]] = _entry_from_response(raw, item)
            write(existing)
        entries = write(existing)
        calls = len(items)

    print(
        f"self_view written: {out_path} objects={len(entries)} "
        f"calls={calls} cost_usd={total_cost:.4f} "
        f"seconds={time.monotonic() - started:.0f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
