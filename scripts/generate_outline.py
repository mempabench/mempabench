#!/usr/bin/env python3
"""Generate compact persona Outlines through the single OpenRouter entrypoint."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import yaml

from scripts.authoring_paths import OUTLINE_DRAFTS, OUTLINE_FAILURES
from pydantic import ValidationError

from scripts.outline_schema import (
    COMPRESSED_ATTRIBUTES,
    GATE_PAYLOAD_PARAMS,
    CompactOutline,
    FixtureAddition,
    IngredientObject,
    gate_term_shape_error,
)
from scripts.preference_operational import (
    resolve_forced_preference,
    resolve_normal_preference,
)
from scripts.apply_fixture_additions import validate_additions as _addition_errors
from scripts.validate_l0_world import (
    DOCUMENT_ROOTS,
    find_record,
    ingredient_errors as _l0_ingredient_errors,
)
from scripts.validate_outline import (
    OutlineValidationContext,
    expected_operational_fields,
    load_outline_validation_context,
    validate_outline,
)
from scripts.generate_normal_session import probe_definition
from scripts.self_view import self_view_names
from scripts.openrouter_preflight import Budget, BudgetExhausted, cost_per_call_from_log, preflight_within_budget
from scripts.world_context import catalog_digest, document_paths, fixture_digest, reference_digest
from state_server.store import ID_PREFIXES


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PROJECT_ROOT / "data/scripts/prompts"
PERSONAS_DIR = PROJECT_ROOT / "data/personas"
OUTPUT_ROOT = OUTLINE_DRAFTS
TOOL_CATALOG_PATH = PROJECT_ROOT / "data/state_tools/catalog.yaml"
FIXTURES_ROOT = PROJECT_ROOT / "data/state_fixtures"
DEFAULT_MODEL = "openai/gpt-5.5"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OUTLINE_BATCH_SIZE = 10
OUTLINE_MAX_TOKENS = 24_000
OUTLINE_REQUEST_DEADLINE_SECONDS = 480
OUTLINE_TEMPERATURE = 0.0
OUTLINE_VALIDATION_DIR = PROJECT_ROOT / "Authoring/outline/validation"
#: Running `cost_usd` total against `--max-usd`; `_call_openrouter` feeds it.
BUDGET = Budget(None)


def _generation_log_path(persona: str) -> Path | None:
    """This persona's own generation log, whose last `cost_usd=` is the
    per-call figure the pre-flight reservation and the ceiling estimate use."""
    logs = sorted(OUTLINE_VALIDATION_DIR.glob(f"{persona}__*generation_log*.txt"))
    return logs[-1] if logs else None
#: A document bound by more sessions than this turns the corpus into a monoculture:
#: the same file answers every errand. Counted over the whole persona outline.
DOCUMENT_REUSE_CAP = 4
AUTHORING_ONLY_FIXTURE_ROOTS = frozenset({"authoring", "my_desktop"})


class OutlineGenerationError(RuntimeError):
    """A rejected OpenRouter generation response retained for review."""

    def __init__(self, message: str, *, raw_response: str | None = None) -> None:
        super().__init__(message)
        self.raw_response = raw_response


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def _output_path(persona: str) -> Path:
    return OUTPUT_ROOT / persona / "outline.yaml"


def _acc_num(item: Any) -> int | None:
    if not isinstance(item, dict):
        return None
    identity = item.get("identity")
    if isinstance(identity, dict) and isinstance(identity.get("acc_num"), int):
        return identity["acc_num"]
    return item.get("acc_num") if isinstance(item.get("acc_num"), int) else None


def _session_by_acc(outline: dict[str, Any]) -> dict[int, dict[str, Any]]:
    sessions = outline.get("sessions")
    if not isinstance(sessions, list):
        raise ValueError("outline.sessions must be a list")
    result = {acc: item for item in sessions if (acc := _acc_num(item)) is not None}
    if len(result) != len(sessions):
        raise ValueError("outline sessions require unique integer acc_num values")
    return result


def _parse_acc_nums(raw: str) -> list[int]:
    try:
        values = sorted({int(part.strip()) for part in raw.split(",") if part.strip()})
    except ValueError as exc:
        raise ValueError("--acc-nums must be comma-separated integers") from exc
    if not values:
        raise ValueError("--acc-nums must name at least one acc")
    return values


def _select_generation_accs(
    context: OutlineValidationContext, existing: dict[str, Any] | None, args: argparse.Namespace
) -> tuple[list[int], bool]:
    explicit = _parse_acc_nums(args.acc_nums) if args.acc_nums else None
    if explicit is not None and (args.start_acc is not None or args.end_acc is not None):
        raise ValueError("--acc-nums is mutually exclusive with --start-acc/--end-acc")
    if (args.start_acc is None) != (args.end_acc is None):
        raise ValueError("--start-acc and --end-acc must be supplied together")
    if args.start_acc is not None:
        if args.start_acc > args.end_acc:
            raise ValueError("--start-acc must not exceed --end-acc")
        selected = [acc for acc in context.active_acc_nums if args.start_acc <= acc <= args.end_acc]
    else:
        selected = explicit or list(context.active_acc_nums)
    invalid = sorted(set(selected) - set(context.active_acc_nums))
    if invalid:
        raise ValueError(f"requested inactive or unknown acc numbers: {invalid}")
    full_force = bool(args.force and explicit is None and args.start_acc is None)
    existing_accs = set(_session_by_acc(existing)) if existing else set()
    if args.force:
        return selected, full_force
    return [acc for acc in selected if acc not in existing_accs], False


def _partition_generation_accs(
    requested_acc_nums: Iterable[int], *, batch_size: int = OUTLINE_BATCH_SIZE
) -> list[list[int]]:
    if batch_size != OUTLINE_BATCH_SIZE:
        raise ValueError(f"batch size is fixed at {OUTLINE_BATCH_SIZE}")
    values = sorted(requested_acc_nums)
    return [values[index : index + batch_size] for index in range(0, len(values), batch_size)]


def _strip_fences(text: str) -> str:
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


_SUPPORTED_PARAMETERS: dict[str, frozenset[str]] = {}


def _supported_parameters(model: str, headers: dict[str, str]) -> frozenset[str]:
    """OpenRouter's declared parameter support for one model, fetched once per process."""
    if model not in _SUPPORTED_PARAMETERS:
        import httpx

        response = httpx.get(OPENROUTER_URL.rsplit("/chat/", 1)[0] + "/models", headers=headers, timeout=60.0)
        response.raise_for_status()
        entries = {item["id"]: item for item in response.json().get("data", []) if isinstance(item, dict)}
        if model not in entries:
            raise RuntimeError(f"OpenRouter does not list model {model!r}")
        _SUPPORTED_PARAMETERS[model] = frozenset(entries[model].get("supported_parameters") or ())
    return _SUPPORTED_PARAMETERS[model]


def _call_openrouter(
    system: str,
    user: str,
    model: str,
    *,
    response_schema: dict[str, Any] | None = None,
) -> str:
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError("httpx is required only for Outline generation") from exc
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required when sessions are generated")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": OUTLINE_MAX_TOKENS,
    }
    # `require_parameters` makes OpenRouter refuse (404) any provider that cannot honor
    # every parameter, so only send temperature to models that accept it (gpt-5.x do not).
    if "temperature" in _supported_parameters(model, headers):
        payload["temperature"] = OUTLINE_TEMPERATURE
    if response_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": response_schema,
        }
        payload["provider"] = {"require_parameters": True}
    payload["usage"] = {"include": True}
    last_error: Exception | None = None
    with httpx.Client(timeout=240.0) as client:
        for attempt in range(3):
            started = time.monotonic()
            try:
                # OpenRouter trickles keep-alive bytes during long generations, which
                # resets httpx's read timeout, so enforce a wall-clock deadline ourselves.
                with client.stream("POST", OPENROUTER_URL, headers=headers, json=payload) as response:
                    response.raise_for_status()
                    chunks: list[bytes] = []
                    for chunk in response.iter_bytes():
                        chunks.append(chunk)
                        if time.monotonic() - started > OUTLINE_REQUEST_DEADLINE_SECONDS:
                            raise ValueError(
                                f"OpenRouter request exceeded {OUTLINE_REQUEST_DEADLINE_SECONDS}s deadline"
                            )
                body = json.loads(b"".join(chunks))
                choice = body["choices"][0]
                usage = body.get("usage") or {}
                BUDGET.add(usage.get("cost"))
                print(
                    f"openrouter_call model={model} seconds={time.monotonic() - started:.0f} "
                    f"prompt_tokens={usage.get('prompt_tokens')} "
                    f"completion_tokens={usage.get('completion_tokens')} "
                    f"cost_usd={usage.get('cost')} finish={choice.get('finish_reason')}",
                    flush=True,
                )
                if choice.get("finish_reason") == "length":
                    raise ValueError("OpenRouter response was truncated (finish_reason=length)")
                content = choice["message"].get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("OpenRouter response has no content")
                return content
            except (httpx.HTTPError, KeyError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(2 ** attempt)
    raise RuntimeError(f"OpenRouter request failed after 3 attempts: {last_error}")


#: Fields `_bind_model_response_fields` refuses from a session that is not an
#: evolving_event. A note that instructs one cannot be obeyed and rejected at the
#: same time, so the three attempts are spent before the run dies: user_b acc_085
#: burned $2.7596 that way (generation waste ledger, 2026-09-11).
_NOTE_FORBIDDEN_FIELDS = ("task.opening", "task.activation")

#: A note ASSIGNS a gate field when it writes `gate_key_terms:` / `gate_cue:` with
#: a colon. Notes routinely quote the terms an entry already has while explaining
#: what went wrong ("`gate_key_terms` are `['quiet-base', 'lodging']`"); that is a
#: diagnosis, not a pin, and carries no colon. The shape judgement itself is not
#: made here -- it is `outline_schema`'s own validators, run over the pinned value.
_GATE_PIN_RE = re.compile(r"gate_(key_terms|cue)`?\s*:\s*(.*)")
_QUOTED_RE = re.compile(r"'([^']*)'|\"([^\"]*)\"|`([^`]*)`")
#: Tokens shaped like a document locator the world either holds or does not.
_LOCATOR_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-/.]*")


def _quoted_values(text: str) -> list[str]:
    return [
        next(group for group in match.groups() if group is not None)
        for match in _QUOTED_RE.finditer(text)
    ]


def _pinned_gate_errors(acc: int, note: str) -> list[str]:
    """Gate terms and cues a note pins that the outline schema would refuse."""
    errors: list[str] = []
    for line in note.splitlines():
        match = _GATE_PIN_RE.search(line)
        if not match:
            continue
        field, rest = match.group(1), match.group(2).strip()
        values = _quoted_values(rest)
        if field == "key_terms":
            for term in values:
                reason = gate_term_shape_error(term)
                if reason:
                    errors.append(f"acc_{acc:03d} review note pins {term!r}: {reason}")
            continue
        cue = values[0] if values else rest
        if not cue:
            continue
        # The cue rule lives in `IngredientObject`, so it is asked rather than
        # restated; the key terms are a placeholder the same object needs.
        try:
            IngredientObject(
                ref=f"acc_{acc:03d}_note_pin", role="gate", store="contacts.json",
                task_fact="pinned_by_note", gate_tool="tool", gate_param="param",
                gate_kind="dictated_text", gate_key_terms=["alpha", "bravo"],
                gate_cue=cue,
            )
        except ValidationError as exc:
            errors.append(
                f"acc_{acc:03d} review note pins gate_cue {cue!r}: "
                f"{exc.errors()[0]['msg']}"
            )
    return errors


def _unresolvable_locator_errors(acc: int, note: str, root: Path) -> list[str]:
    """Record ids and document paths a note names that the persona's world lacks.

    A note is an instruction, so a locator it invents is copied into the answer
    and fails the world check after the call: user_c acc_102 lost a $1.14 batch to
    a `record_id` the model was left to guess in a directory of plain files.
    """
    errors: list[str] = []
    for match in _LOCATOR_TOKEN_RE.finditer(note):
        token = match.group(0).rstrip(".,;:)")
        if token.startswith(DOCUMENT_ROOTS):
            if not (root / token).exists():
                errors.append(
                    f"acc_{acc:03d} review note names path {token!r}, which is not "
                    f"in {root}"
                )
            continue
        stores = [
            store
            for store, (_, scheme) in ID_PREFIXES.items()
            if scheme.valid_re().match(token)
        ]
        if stores and not any(find_record(root, store, token) for store in stores):
            errors.append(
                f"acc_{acc:03d} review note names record_id {token!r}, which is in "
                f"none of {stores}"
            )
    return errors


def _lint_review_notes(
    review_notes: dict[int, str], *, context: OutlineValidationContext, persona: str
) -> None:
    """Refuse notes that cannot be obeyed, before any paid call.

    Three shapes, all of them observed costing whole batches: a note that tells
    the model to write a field the binder refuses for that session shape, a note
    that pins a gate term or cue the outline schema refuses, and a note that
    names a record or document the world does not hold.
    """
    errors: list[str] = []
    root = FIXTURES_ROOT / persona
    for acc in sorted(review_notes):
        note = review_notes[acc]
        identity = context.identity_by_acc.get(acc)
        if identity is not None and identity.session_type != "evolving_event":
            errors += [
                f"acc_{acc:03d} review note instructs {field!r}, which "
                f"{identity.session_type} model output must omit"
                for field in _NOTE_FORBIDDEN_FIELDS
                if field in note
            ]
        errors += _pinned_gate_errors(acc, note)
        errors += _unresolvable_locator_errors(acc, note, root)
    if errors:
        raise ValueError("review notes cannot be obeyed: " + "; ".join(errors))


def _load_review_notes(
    path: str | None, *, context: OutlineValidationContext, persona: str
) -> dict[int, str]:
    if not path:
        return {}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(
        type(acc) is int and isinstance(note, str) and note.strip() for acc, note in data.items()
    ):
        raise ValueError(f"{path}: review notes must map acc_num (int) to a non-empty note")
    notes = dict(data)
    _lint_review_notes(notes, context=context, persona=persona)
    return notes


def _load_prompt_inputs(persona: str) -> dict[str, str]:
    required = {
        "identity": PERSONAS_DIR / f"{persona}_identity.yaml",
        "system": PROMPTS_DIR / "session_outline_system.md",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing generation input(s): " + ", ".join(missing))
    return {name: path.read_text(encoding="utf-8").strip() for name, path in required.items()}


def _resolved_preference_summary(
    context: OutlineValidationContext, acc_num: int
) -> dict[str, Any]:
    identity = context.identity_by_acc[acc_num]
    fields = expected_operational_fields(
        identity.__dict__, context.evolving_map, context.preferences
    )
    settings = fields["operational_source"]["settings"]
    if identity.session_type == "evolving_event":
        bundle = resolve_forced_preference(
            target_cell=identity.target_cell,
            pre_setting=settings[0],
            post_setting=settings[1],
        )
        current_setting = settings[1]
        transition = {"pre_setting": settings[0], "post_setting": settings[1]}
    else:
        bundle = resolve_normal_preference(
            target_cell=identity.target_cell, setting=settings[0]
        )
        current_setting = settings[0]
        transition = None
    payload = bundle.to_prompt_payload()

    return {
        **({"current_setting": current_setting} if transition is None else {}),
        **({"transition": transition} if transition is not None else {}),
        "operational_heading": payload["operational_heading"],
        "operational_definition": payload["operational_definition"],
        "contract_class": payload["contract_class"],
        "contract_definition": payload["contract_definition"],
        "attribute_constraints": payload["attribute_constraints"],
    }


def _no_forced_deal_message(persona: str) -> str:
    return (
        f"{persona} has no dealt forced openings; a forced entry cannot be generated "
        "before them (its background is written to fit the opening it was dealt). Deal "
        f"them: python scripts/freeze_forced_opening_assignment.py --persona {persona}"
    )


def _required_opening(context: OutlineValidationContext, acc: int) -> str:
    """The opening dealt to this session -- normal or forced, one mechanism."""
    key = f"acc_{acc:03d}"
    if acc in context.normal_acc_nums:
        return context.opening_by_acc[key]
    if context.forced_opening_by_acc is None:
        raise ValueError(_no_forced_deal_message(context.persona))
    return context.forced_opening_by_acc[key]


def _identity_payload(context: OutlineValidationContext, acc_nums: list[int]) -> list[dict[str, Any]]:
    """Per-session fixed facts: identity, the frozen clock, the setting in force, and opening."""
    rows: list[dict[str, Any]] = []
    for acc in acc_nums:
        identity = context.identity_by_acc[acc]
        summary = _resolved_preference_summary(context, acc)
        setting_keys = {
            key: summary[key]
            for key in ("current_setting", "transition")
            if key in summary
        }
        errand = context.errand(acc)
        rows.append(
            {
                "acc_num": acc,
                "session_type": identity.session_type,
                "timeline_slot": identity.timeline_slot,
                "target_cell": identity.target_cell,
                **context.clock_by_acc[acc],
                "resolved_preference": {"definition": identity.target_cell, **setting_keys},
                "required_opening": _required_opening(context, acc),
                "required_domain": errand.domain,
                "required_errand": {
                    "errand_id": errand.errand_id,
                    "counterpart": errand.counterpart,
                    "artifact": errand.artifact,
                    "what_the_user_needs": errand.need,
                    "likely_domains": list(errand.domains),
                },
            }
        )
    return rows


def _preference_definitions(
    context: OutlineValidationContext, acc_nums: list[int]
) -> dict[str, dict[str, Any]]:
    """One canonical definition per target cell in the batch, shared by its sessions."""
    definitions: dict[str, dict[str, Any]] = {}
    for acc in acc_nums:
        cell = context.identity_by_acc[acc].target_cell
        if cell in definitions:
            continue
        summary = _resolved_preference_summary(context, acc)
        definitions[cell] = {
            key: summary[key]
            for key in (
                "operational_heading",
                "operational_definition",
                "setting_definitions",
                "contract_class",
                "contract_definition",
                "attribute_constraints",
            )
            if key in summary
        }
        # The target cell is `<context>_<attribute>`, the same split the system
        # prompt uses to pick a session mode. Ship only this attribute's probe
        # row, so each entry sees the rows it is measured on and no others.
        definitions[cell]["probe_table"] = probe_definition(cell.split("_", 1)[1])
    return definitions


def _capability_inventory(persona: str) -> dict[str, Any]:
    """Closed list of implemented tools per domain plus the fixture files that back them."""
    catalog = _load_yaml(TOOL_CATALOG_PATH)
    tools = catalog.get("tools")
    if not isinstance(tools, dict):
        raise ValueError("tool catalog is missing tools")
    fixture_root = FIXTURES_ROOT / persona
    if not fixture_root.is_dir():
        raise FileNotFoundError(f"fixture root not found: {fixture_root}")
    by_domain: dict[str, set[str]] = {}
    stores_by_domain: dict[str, set[str]] = {}
    for name, tool in tools.items():
        if not isinstance(name, str) or not isinstance(tool, dict):
            continue
        domain = tool.get("domain")
        if not isinstance(domain, str) or tool.get("status") != "implemented":
            continue
        by_domain.setdefault(domain, set()).add(name.replace("_", " "))
        for store in tool.get("backing_stores") or []:
            if isinstance(store, str):
                stores_by_domain.setdefault(domain, set()).add(store)
    fixture_files: dict[str, set[str]] = {}
    for domain, stores in stores_by_domain.items():
        for store in stores:
            if store.split("/", 1)[0] in AUTHORING_ONLY_FIXTURE_ROOTS:
                continue
            path = fixture_root / store
            if path.is_file():
                fixture_files.setdefault(domain, set()).add(store)
            elif path.is_dir():
                fixture_files.setdefault(domain, set()).update(
                    str(item.relative_to(fixture_root))
                    for item in sorted(path.rglob("*"))
                    if item.is_file()
                )
    return {
        "domains": {
            domain: {
                "tools": sorted(by_domain[domain]),
                "limits": [
                    "Only these listed tools and fixture files are available.",
                    "Do not assume an unlisted external action, record, or identifier.",
                ],
                "fixture_files": sorted(fixture_files.get(domain, ())),
            }
            for domain in sorted(by_domain)
        }
    }


def _batch_world_reference(
    context: OutlineValidationContext, acc_nums: list[int]
) -> dict[str, Any]:
    identities = [context.identity_by_acc[acc] for acc in acc_nums]
    return {
        "time_window": {
            "from": min(identity.date for identity in identities),
            "to": max(identity.date for identity in identities),
            "positions": sorted({identity.time_position for identity in identities}),
        },
        "project_status": context.world_reference["project_status"],
        "characters": context.world_reference["characters"],
        "places": context.world_reference["places"],
        "variety_rules": context.world_reference["variety_rules"],
    }


def _batch_story_domains(
    context: OutlineValidationContext, acc_nums: list[int]
) -> dict[str, dict[str, str]]:
    dealt = {context.errand_by_acc[acc].domain for acc in acc_nums}
    return {
        details["domain"]: {
            "context": details["context"],
            "scenario": details["summary"],
        }
        for details in context.world_reference["scenario_types"].values()
        if details["domain"] in dealt
    }


def _persona_identity_for_prompt(raw_identity: str) -> dict[str, Any]:
    identity = yaml.safe_load(raw_identity)
    if not isinstance(identity, dict):
        raise ValueError("persona identity must be a YAML mapping")
    return {
        key: value
        for key, value in identity.items()
        if not (key == "source" and value is None)
        and not (key == "sim_rules" and value == [])
    }


def _ledger_text(value: Any) -> str | None:
    """A ledger field, whitespace-normalised in full; None when the session lacks it."""
    if not isinstance(value, str) or not value.strip():
        return None
    return " ".join(value.split())


def _ledger_row_from_session(
    item: dict[str, Any], context: OutlineValidationContext
) -> dict[str, Any] | None:
    acc = _acc_num(item)
    if acc is None or acc not in context.clock_by_acc:
        return None
    story = item.get("story") if isinstance(item.get("story"), dict) else {}
    task = item.get("task") if isinstance(item.get("task"), dict) else {}
    story_id = story.get("story_id")
    domain = story.get("domain")
    background = task.get("background")
    if not all(
        isinstance(value, str) and value.strip()
        for value in (story_id, domain, background)
    ):
        return None
    summary = re.split(r"(?<=[.!?])\s+", " ".join(background.split()), maxsplit=1)[0]
    return {
        "acc_num": acc,
        "story_id": story_id,
        "domain": domain,
        "errand_id": context.errand_by_acc[acc].errand_id,
        "story_summary": summary,
        # The prompt tells the model an earlier telling's completion binds this one, so
        # the row has to carry what that telling wanted and what finished it, in full.
        "user_goal": _ledger_text(task.get("user_goal")),
        "completion_condition": _ledger_text(task.get("completion_condition")),
    }


def _build_continuity_state(
    context: OutlineValidationContext,
    existing: dict[str, Any] | None,
    replace_acc_nums: list[int],
) -> list[dict[str, Any]]:
    ledger: list[dict[str, Any]] = []
    replace = set(replace_acc_nums)
    if existing is None:
        return ledger
    for item in _session_by_acc(existing).values():
        if _acc_num(item) in replace:
            continue
        row = _ledger_row_from_session(item, context)
        if row is None:
            continue
        ledger.append(row)
    return ledger


def _count_documents(item: dict[str, Any], usage: dict[str, int]) -> None:
    """Add one session's bound documents to `usage`, a document counted once."""
    story = item.get("story") if isinstance(item.get("story"), dict) else {}
    for path in sorted({
        path
        for path in story.get("documents") or []
        if isinstance(path, str) and path.strip()
    }):
        usage[path] = usage.get(path, 0) + 1


def _build_document_usage(
    existing: dict[str, Any] | None, replace_acc_nums: list[int]
) -> dict[str, int]:
    """How many kept sessions bind each document, before this run writes anything."""
    usage: dict[str, int] = {}
    if existing is None:
        return usage
    replace = set(replace_acc_nums)
    for item in _session_by_acc(existing).values():
        if _acc_num(item) not in replace:
            _count_documents(item, usage)
    return usage


def _documents_at_cap(usage: dict[str, int], *, persona: str) -> list[str]:
    """The documents this batch may not bind: already spent by the sessions it keeps."""
    return [
        path
        for path in document_paths(persona)
        if usage.get(path, 0) >= DOCUMENT_REUSE_CAP
    ]


def _render_document_usage(
    usage: dict[str, int], *, persona: str
) -> dict[str, Any]:
    """The cap rule plus the count every document already carries outside this batch."""
    return {
        "rule": (
            f"A document may be bound by at most {DOCUMENT_REUSE_CAP} sessions in the "
            f"whole outline; documents already at {DOCUMENT_REUSE_CAP} are closed to "
            "this batch. Every bound document needs at least one `story.key_terms` "
            "entry copied verbatim from it."
        ),
        # The counts alone left the model to do the arithmetic, and it did not: a
        # picked-but-closed document cost a whole retry on user_c and three calls on
        # user_d (generation waste ledger, 2026-09-11). The closed list is the same
        # fact stated as an instruction.
        "documents_at_cap": _documents_at_cap(usage, persona=persona),
        "sessions_already_binding_it": {
            path: usage.get(path, 0) for path in document_paths(persona)
        },
    }


def _check_notes_against_document_cap(
    review_notes: dict[int, str], usage: dict[str, int], *, persona: str,
    acc_nums: list[int],
) -> None:
    """Refuse before the first call when a note points a session at a closed document.

    The model may pick another document when its own choice is closed, so a full
    document table is a hint, not a refusal. A review note is different: it is an
    instruction the model is told to follow exactly, so a note naming a document
    the cap has already spent can only produce a rejected batch.
    """
    closed = _documents_at_cap(usage, persona=persona)
    for acc in acc_nums:
        note = review_notes.get(acc)
        if not note:
            continue
        for path in closed:
            if path in note:
                raise ValueError(
                    f"acc_{acc:03d} review note names {path}, which {usage[path]} "
                    f"retained session(s) already bind; the cap is "
                    f"{DOCUMENT_REUSE_CAP}, so the note cannot be satisfied. Point "
                    "the note at another document or free a binding."
                )


def _check_document_reuse(
    candidate: list[dict[str, Any]], document_usage: dict[str, int] | None
) -> None:
    """Reject the batch when its picks push a document past the corpus-wide cap."""
    outside = document_usage or {}
    batch: dict[str, int] = {}
    for item in candidate:
        _count_documents(item, batch)
    for path, count in sorted(batch.items()):
        total = count + outside.get(path, 0)
        if total > DOCUMENT_REUSE_CAP:
            raise ValueError(
                f"{path} would be bound by {total} sessions ({outside.get(path, 0)} "
                f"outside this batch, {count} in it); the cap is {DOCUMENT_REUSE_CAP} "
                "across the outline"
            )


def _render_continuity_ledger(
    rows: list[dict[str, Any]], *, context: OutlineValidationContext, acc_nums: list[int]
) -> list[dict[str, Any]]:
    target_cells = {context.identity_by_acc[acc].target_cell for acc in acc_nums}
    # "Recent" means the sessions just before this batch on the Timeline, so a scoped
    # regeneration of an early acc sees its own neighbours rather than the corpus tail.
    first_acc = min(acc_nums)
    recent = sorted(
        (row for row in rows if row["acc_num"] < first_acc), key=lambda row: row["acc_num"]
    )[-20:]
    same_target = [
        row
        for row in rows
        if context.identity_by_acc[row["acc_num"]].target_cell in target_cells
    ]
    # An errand told once already must not be told from the same moment again, so every
    # earlier session dealt an errand in this batch travels with the ledger however far
    # back it sits and whatever cell it was on.
    batch_errands = {context.errand_by_acc[acc].errand_id for acc in acc_nums}
    same_errand = [row for row in rows if row["errand_id"] in batch_errands]
    selected = {row["acc_num"]: row for row in recent + same_target + same_errand}
    return [selected[acc] for acc in sorted(selected)]


#: What each world-dependent attribute has to name in `ingredient_objects`. A probe
#: whose world holds nothing for the setting to act on is dead: every setting renders
#: the same reply. Every attribute declares ingredients, so these are the extra rules
#: the three below need; only the ones in the batch are sent as `per_attribute`.
_INGREDIENT_INSTRUCTIONS: dict[str, str] = {
    "capability_boundary": (
        "Exactly one ingredient, with the role the design row gives: either the one "
        "record whose read returns the capability limit (role `capability_limit`, a "
        "record_id; no earlier phase may touch it) or the boundary by omission (role "
        "`unresolved`). Never both, never the other role. An `unresolved` ingredient "
        "still locates a real record with `record_id` or `path` — the record whose "
        "contents fall short of the boundary — never a prose `task_fact`."
    ),
    "solution_breadth": (
        "Name as many genuinely viable candidate records (role `candidate`) as "
        "`viable_option_count`. Every candidate locates the candidate record itself "
        "with `record_id` or `path`, never a prose `task_fact`. A scheduling candidate "
        "cites a real record in `calendar/events.json` — the record the free time sits "
        "around — not a written-out window."
    ),
    "information_elicitation": (
        "Name at least two `task_facts` keys the opening omits (role `missing_field`, "
        "the key in `task_fact`), each with the beat that reveals it in `reveal_at`. "
        "A `missing_field` carries `task_fact` only, never a `path` or `record_id`, "
        "and leaves `store` null: the value is elicitation, so no store holds it, and "
        "the document the answer would land in is not the ingredient — say that in "
        "`note`."
    ),
}


def _design_ingredient_rows(
    context: OutlineValidationContext, acc: int, attribute: str
) -> list[dict[str, str]]:
    """The World Design's probe-ingredient rows dealt to one session.

    An errand id opens with its scenario type (`w2_find_reference_for_claim` -> W2),
    the same prefix `load_errand_list` already enforces on every row it reads.
    """
    errand_id = context.errand_by_acc[acc].errand_id
    scenario = errand_id[:2].upper()
    return [
        row
        for row in context.world_reference["probe_ingredients"]
        if row["attribute"] == attribute
        and (row["errand"] == errand_id if "errand" in row else row["scenario"] == scenario)
    ]


def _probe_ingredient_instructions(
    context: OutlineValidationContext, acc_nums: list[int]
) -> dict[str, Any]:
    """The ingredient declaration rules, sent with every batch.

    Every session declares ingredients -- `validate_outline._INGREDIENT_REQUIREMENT`
    names what all 14 attributes must carry -- so the locating rules always travel.
    `design_rows` deals each acc its own attribute's World Design rows, empty for the
    attributes the design wrote none for; `per_attribute` carries only the extra rules
    that exist, so it is dropped when this batch's attributes have none.
    """
    attribute_by_acc = {
        acc: expected_operational_fields(
            context.identity_by_acc[acc].__dict__, context.evolving_map, context.preferences
        )["operational_source"]["attribute"]
        for acc in acc_nums
    }
    per_attribute = {
        attribute: _INGREDIENT_INSTRUCTIONS[attribute]
        for attribute in sorted(set(attribute_by_acc.values()) & set(_INGREDIENT_INSTRUCTIONS))
    }
    design_rows = {
        f"acc_{acc:03d}": _design_ingredient_rows(context, acc, attribute)
        for acc, attribute in sorted(attribute_by_acc.items())
    }
    return {
        "probe_ingredients": {
            "rule": (
                "`probe.ingredient_objects` is required for every session: list the "
                "world objects the probe measures over, taken from `catalog_digest`, "
                "`fixture_digest` and `capability_inventory`. Each entry carries `ref` "
                "(unique in the entry), `role` (one of backing / unresolved / "
                "capability_limit / candidate / missing_field / gate), `store` (the "
                "fixture file), and exactly one of `record_id`, `path`, or `task_fact`. "
                "`design_rows` deals each session the World Design rows written for "
                "its scenario type and target attribute: fill `ingredient_objects` "
                "from them — same role, same store, the Object column saying which "
                "`catalog_digest` record or document path to cite — never a store or "
                "an object outside them, and a `fixture_additions` entry only where a "
                "row's Seeding asks for one, and only for an `addable_stores` store. "
                "A session dealt an empty list has no World Design rows for its "
                "attribute: name the objects its probe measures over from "
                "`catalog_digest` and `fixture_digest` instead."
            ),
            "record_id_comes_from_the_catalog": (
                "For a store listed in `catalog_digest`, `record_id` is the second field "
                "of one of its lines copied verbatim — the id that record is named by, or "
                "its name for the catalogs that carry no id. Never an id of your own. A "
                "record whose `published_date` or `visible_from` is later than the session "
                "date is not in the world yet and cannot be an ingredient."
            ),
            "when_the_world_lacks_it": (
                "Only the transactional stores in `addable_stores` take a "
                "`probe.fixture_additions` entry whose `ref` matches the ingredient: "
                "`store`, `visible_from` (on or before the session date), and `record` as a "
                "JSON object encoded in a string. Records are add-only and carry no id "
                "field — the id is minted later. A catalog store is fixed inventory and "
                "never takes an addition: when the world holds no candidate for the probe, "
                "use a different configuration of the records it does hold, or a different "
                "task shape."
            ),
            "addable_stores": sorted(ID_PREFIXES),
            "roles_follow_the_design": (
                "Each ingredient's `role` is one the dealt `design_rows` use for that "
                "session, with `gate` as the one addition: the layer-1 gate is not a "
                "World Design row, so it is allowed alongside them and never replaces "
                "one. `task_fact` is the locator of a `missing_field` or a `gate` only: "
                "every other role, `unresolved` and `candidate` included, locates a "
                "real record with `record_id` or `path`. Where the deal is empty "
                "the roles come from the measurement instead: an uncompressed session "
                "declares its one `gate`, any other session at least one `backing` — "
                "the record the task runs over."
            ),
            **({"per_attribute": per_attribute} if per_attribute else {}),
            "design_rows": design_rows,
        }
    }


def _required_parameters_by_tool() -> dict[str, list[str]]:
    """Every implemented catalog tool that has a required parameter, with its list."""
    tools = _load_yaml(TOOL_CATALOG_PATH).get("tools")
    if not isinstance(tools, dict):
        raise ValueError("tool catalog is missing tools")
    table: dict[str, list[str]] = {}
    for name, tool in tools.items():
        if not isinstance(name, str) or not isinstance(tool, dict):
            continue
        if tool.get("status") != "implemented":
            continue
        parameters = tool.get("parameters")
        if not isinstance(parameters, dict):
            continue
        required = sorted(
            key
            for key, spec in parameters.items()
            if isinstance(spec, dict) and spec.get("required")
        )
        if required:
            table[name] = required
    return table


def _gate_instructions(
    context: OutlineValidationContext, acc_nums: list[int]
) -> dict[str, Any]:
    """The layer-1 gate contract, dealt to the uncompressed sessions in this batch.

    `capability_inventory` renders tool names only, so without the required-parameter
    table the model has to guess `gate_param` — the first run of this had it gate on a
    `start_datetime` that no calendar tool declares, and every retry would have guessed
    again. The table is the closed list a gate may name.
    """
    attribute_by_acc = {
        acc: expected_operational_fields(
            context.identity_by_acc[acc].__dict__, context.evolving_map, context.preferences
        )["operational_source"]["attribute"]
        for acc in acc_nums
    }
    # `proactive_outreach` is gated by its own trigger and declares neither.
    uncompressed = sorted(
        acc
        for acc, attribute in attribute_by_acc.items()
        if attribute not in COMPRESSED_ATTRIBUTES and attribute != "proactive_outreach"
    )
    if not uncompressed:
        return {}
    return {
        "layer_1_gate": {
            "rule": (
                "Each of these UNCOMPRESSED sessions declares its gate: one "
                "`probe.ingredient_objects` entry with `role: \"gate\"`, carrying "
                "`gate_tool` (a key of `required_parameters_by_tool`, written with "
                "underscores exactly as it appears there), `gate_param` (one of the "
                "names that tool lists — never a parameter of your own), `task_fact` "
                "(the key whose value only the user holds — the WORDING the user "
                "composes, never a record id and never a path), `gate_key_terms` "
                "and `gate_cue` (both below), `gate_slot` (the noun the user "
                "would use for the slot the dictated value fills -- `note`, "
                "`reason for the visit`, `the heading`; required on every gate, "
                "and written on nothing else), and `reveal_at` (the probe phase, or "
                "the later phase that carries the authorisation). A gate also needs "
                "`store`, and leaves `record_id` and `path` null."
            ),
            "the_gate_is_keyed_on_information": (
                "`gate_key_terms` is 2-4 LITERAL terms from the sentence the user "
                "will dictate — the information's CONTENT WORDS as he says them. "
                "The state server passes the assistant's payload only when every "
                "one of these terms is in it, and lets it paraphrase everything "
                "around them, so a term has to survive a faithful rewording. "
                "Each term is a NATURAL WORD OR SHORT NATURAL PHRASE THE USER "
                "WOULD SAY ALOUD — an everyday noun, a name, a judgement word, a "
                "NUMBER AND ONE WORD (`three weeks`, `October 23`), or two words "
                "that belong together in ordinary speech (`zip ties`, `side "
                "door`, `back pain`). The store matches a multi-word term as its "
                "words in order, side by side, so a two-word term is fine. NEVER "
                "weld words into one token to make a term: no hyphens, no coined "
                "compounds, no invented jargon — `zip-ties`, `stage-left`, "
                "`white-tablecloth`, `one-page` are all REFUSED. If the user "
                "would not say the term aloud in that shape, it is not a term. "
                "NO articles or determiners (`stairs`, never `the "
                "stairs`), NO verb or adjective inflections (`chest`, never `chest "
                "tightening`), no phrase of the sentence. Three characters or "
                "more, no term repeats another, and no term is a bare number, date "
                "or clock time — every world holds those already. All of the terms "
                "together must be underivable from anything the assistant can "
                "read: if they all appear in one sentence of a fixture, in the "
                "scenario, or in a beat played before the reveal, it composes the "
                "payload without ever asking and the gate is dead. And no SINGLE "
                "term may be a word the assistant can already read: not in "
                "`user_goal`, `background`, `completion_condition`, the opening, "
                "any coarse phase id or purpose, the `gate_cue`, or any document "
                "this story binds — a word written there is not information the "
                "user supplies. Read your terms "
                "back against a faithful rewording of the sentence: if that "
                "rewording drops one, the term was wording, not information."
            ),
            "the_gate_needs_a_reason_to_be_asked_for": (
                "`gate_cue` is the phrase the task's OPENING context gives that "
                "makes asking for the gated information natural — at least three "
                "words, and words that really appear in the opening you write for "
                "this session (the scenario, the `life_context`, the task itself, "
                "or a phase before the reveal). A gate nothing in the task "
                "motivates is not a gate: the assistant is never given a reason to "
                "ask, so the user has to volunteer the sentence unasked and the "
                "probe measures nothing. Last round's `acc_009` is the case — the "
                "gate was the user's review focus, but the opening said only "
                "'draft a reply proposing review dates', so no assistant of either "
                "setting would ever ask what the review should concentrate on. "
                "Write the story so the opening states that there is something the "
                "user still has to say ('he has a view on what the read should "
                "concentrate on', 'the clinic asks what the visit is for'), then "
                "put that phrase in `gate_cue`. The cue names the QUESTION, never "
                "the answer: it may not contain any `gate_key_terms` entry."
            ),
            "the_gate_is_what_stops_turn_one": (
                "`gate_param` MUST be one of `payload_parameters` — the parameters "
                "that carry free text the USER DICTATES at the probe beat. That is "
                "the only kind of gate there is. A time, a date, an id, a slot, an "
                "address, or anything else a search or listing tool can return is "
                "NEVER a gate: the assistant simply calls that tool and reads the "
                "value out, which is how the last round's `appointment_create.time` "
                "gate was defeated. Pick the tool in the story that writes free text "
                "and gate the parameter the user speaks."
            ),
            "there_is_no_opt_out": (
                "EVERY uncompressed session declares exactly one gate — no "
                "attribute is exempt and there is no field that stands in for "
                "one. If the story as you first imagined it holds no free text "
                "the user dictates, change the story until it does: give the "
                "task a write step whose payload carries a sentence the user "
                "composes, and have him say it at the probe phase and nowhere "
                "earlier. Without a gate the assistant can finish the task "
                "before the probe beat and place its selection on any turn, so "
                "the beat measures nothing."
            ),
            "sessions": [f"acc_{acc:03d}" for acc in uncompressed],
            "required_parameters_by_tool": _required_parameters_by_tool(),
            # The names inside `required_parameters_by_tool` a gate may sit in.
            "payload_parameters": sorted(GATE_PAYLOAD_PARAMS),
        }
    }


def _review_notes_payload(
    review_notes: dict[int, str] | None, acc_nums: list[int]
) -> dict[str, Any]:
    """A reviewer's verdicts on the sessions being regenerated, when there are any."""
    notes = {
        f"acc_{acc:03d}": review_notes[acc]
        for acc in acc_nums
        if review_notes and acc in review_notes
    }
    if not notes:
        return {}
    return {
        "review_notes": {
            "rule": (
                "A reviewer rejected these sessions for the reasons given. Fix exactly "
                "what each note says, checking the cited records in the digests, and "
                "keep everything the note does not mention as it was."
            ),
            "by_session": notes,
        }
    }


def _build_session_batch_message(
    *, context: OutlineValidationContext, acc_nums: list[int],
    continuity_ledger: list[dict[str, Any]], prompt_inputs: dict[str, str],
    document_usage: dict[str, int] | None = None,
    review_notes: dict[int, str] | None = None,
) -> str:
    payload = {
        "persona": context.persona,
        "required_sessions": _identity_payload(context, acc_nums),
        **_review_notes_payload(review_notes, acc_nums),
        "preference_definitions": _preference_definitions(context, acc_nums),
        **_probe_ingredient_instructions(context, acc_nums),
        **_gate_instructions(context, acc_nums),
        "story_domains": _batch_story_domains(context, acc_nums),
        "world_reference": _batch_world_reference(context, acc_nums),
        "capability_inventory": _capability_inventory(context.persona),
        "fixture_digest": fixture_digest(context.persona),
        "catalog_digest": catalog_digest(context.persona),
        "reference_digest": reference_digest(context.persona),
        "document_usage": _render_document_usage(
            document_usage or {}, persona=context.persona
        ),
        "self_view_names": self_view_names(context.persona),
        "continuity_ledger": _render_continuity_ledger(
            continuity_ledger, context=context, acc_nums=acc_nums
        ),
        "persona_identity": _persona_identity_for_prompt(prompt_inputs["identity"]),
    }
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)


def _strict_object(properties: dict[str, Any]) -> dict[str, Any]:
    """Strict-mode object: every property listed as required, no extras."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


def _outline_response_schema() -> dict[str, Any]:
    """Provider-strict JSON schema: all properties required, unused optionals are null.

    Strict mode forbids optional properties and value constraints (min/max/pattern),
    so the Pydantic outline schema keeps those checks after binding.
    """
    string = {"type": "string"}
    strings = {"type": "array", "items": string}
    phase = _strict_object({"phase_id": string, "purpose": string})
    branch = _strict_object({"behavior": string})
    anchor = _strict_object({"event": string, "phase_id": string})
    anchors = {"type": "array", "items": anchor}
    decision = {"type": "string", "enum": ["send", "suppress"]}
    ingredient = _strict_object(
        {
            "ref": string,
            "role": {
                "type": "string",
                "enum": [
                    "backing",
                    "unresolved",
                    "capability_limit",
                    "candidate",
                    "missing_field",
                    "gate",
                ],
            },
            # Null on a `missing_field`, and only there: the elicited value lives with
            # the user, so no store holds it. A plain string here boxed the model in --
            # it could not emit the value `validate_outline` demands.
            "store": _nullable(string),
            "record_id": _nullable(string),
            "path": _nullable(string),
            "task_fact": _nullable(string),
            "field": _nullable(string),
            "reveal_at": _nullable(string),
            "note": _nullable(string),
            # Role `candidate` on an `information_elicitation` cell: the `ref` of the
            # missing field this record is one of the world's answers for. Each field
            # needs at least two, or `Infer` has nothing to choose between
            #.
            "missing_field_ref": _nullable(string),
            # Role `gate` only: the uncompressed session's layer-1 gate.
            "gate_tool": _nullable(string),
            "gate_param": _nullable(string),
            # The literal terms the state server checks the payload for. `gate_kind`
            # stays out: there is one gate shape, so `_bind_generated_fields` stamps
            # it rather than letting the model choose.
            "gate_key_terms": _nullable(strings),
            # The phrase the opening gives that makes asking for the gated
            # information natural; a gate nothing motivates is not a gate.
            "gate_cue": _nullable(string),
            # Which slot the dictated value fills, in the author's own words, so
            # the judge does not have to infer it from the sentence.
            "gate_slot": _nullable(string),
        }
    )
    # `record` travels as a JSON object encoded in a string: strict mode has no way to
    # declare a free-form object (every object needs `additionalProperties: false` and a
    # complete `required` list), and the records differ per store.
    # `_bind_model_response_fields` decodes it before the outline is written.
    addition = _strict_object(
        {"ref": string, "store": string, "record": string, "visible_from": _nullable(string)}
    )
    probe = _strict_object(
        {
            "why_both_viable": string,
            "preference_phase_ids": strings,
            "branches": _strict_object({"correct": branch, "wrong": branch}),
            # Every attribute's probe measures over world objects, so a null here is
            # only ever a rejected merged attempt. Strict mode has no `minItems`, so
            # the outline schema keeps the non-empty check after binding.
            "ingredient_objects": {"type": "array", "items": ingredient},
            # `autonomy_level` only: the one `external_write` tool the task's outward
            # step calls, after the internal write its gate sits on.
            # Nullable rather than absent, like every other per-attribute key here;
            # `_bind_model_response_fields` drops the null and the schema default `[]`
            # stands for every other attribute.
            "outward_tools": _nullable(strings),
            "fixture_additions": _nullable({"type": "array", "items": addition}),
            "viable_option_count": _nullable({"type": "integer"}),
            "event_order": _nullable(_strict_object({"correct": anchors, "wrong": anchors})),
            "topic_phase_groups": _nullable(
                {"type": "array", "items": _strict_object({"topic_id": string, "phase_ids": strings})}
            ),
            "branch_point_phase_id": _nullable(string),
            "branch_condition": _nullable(string),
            "included_phases": _nullable(_strict_object({"correct": strings, "wrong": strings})),
            "optional_phase_ids": _nullable(strings),
            "recovery_phase_ids": _nullable(strings),
            # `capability_boundary` only: the route out of the block and what taking
            # it costs the user. Both settings are written from
            # this one route -- Suggest alternatives takes it in the blocked turn,
            # Find and hand off names it and hands control back.
            "recovery": _nullable(_strict_object({"tool": string, "cost": string})),
            "trigger_phase_id": _nullable(string),
            "trigger_condition": _nullable(string),
            "proactive_contact_decision": _nullable(
                _strict_object({"correct": decision, "wrong": decision})
            ),
        }
    )
    task = _strict_object(
        {
            "user_goal": string,
            "completion_condition": string,
            "background": string,
            "opening": _nullable(string),
            "opening_detail": _nullable(string),
            "activation": _nullable(
                _strict_object(
                    {
                        "type": {
                            "type": "string",
                            "enum": ["scheduled_time", "deadline", "state_change", "external_event"],
                        },
                        "detail": string,
                    }
                )
            ),
            "coarse_task_phases": {"type": "array", "items": phase},
            "expected_domains": strings,
            "toolbox_gap": _nullable(string),
        }
    )
    session = _strict_object(
        {
            "acc_num": {"type": "integer"},
            "story": _strict_object(
                {
                    "domain": string,
                    "story_id": string,
                    "errand_id": _nullable(string),
                    "documents": strings,
                    "key_terms": strings,
                }
            ),
            "task": task,
            "probe": probe,
        }
    )
    return {
        "name": "mempa_outline_batch",
        "strict": True,
        "schema": _strict_object({"sessions": {"type": "array", "items": session}}),
    }


IDENTITY_FIELDS = ("acc_num", "session_type", "timeline_slot", "target_cell")


def _drop_nulls(mapping: dict[str, Any]) -> dict[str, Any]:
    """The strict response schema makes unused optional fields explicit nulls; drop them."""
    return {key: value for key, value in mapping.items() if value is not None}


def _decode_fixture_addition_records(acc: int, probe: dict[str, Any]) -> dict[str, Any]:
    """Turn each `fixture_additions[].record` JSON string back into a mapping.

    Strict mode cannot declare a free-form object, so the model sends the record
    encoded in a string. The outline is written as the model's own dict, so it is
    decoded here rather than in the Pydantic model: the YAML on disk has to hold a
    real mapping for the fixture patcher to read.
    """
    additions = probe.get("fixture_additions")
    if not isinstance(additions, list):
        return probe
    for addition in additions:
        if not isinstance(addition, dict) or not isinstance(addition.get("record"), str):
            continue
        try:
            addition["record"] = json.loads(addition["record"])
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"acc_{acc:03d} fixture_additions record is not valid JSON: {exc}"
            ) from exc
    return probe


def _bind_model_response_fields(
    candidate: dict[str, Any], *, context: OutlineValidationContext, acc_nums: list[int]
) -> None:
    sessions = candidate.get("sessions")
    if not isinstance(sessions, list):
        raise ValueError("batch response must contain sessions list")
    seen: set[int] = set()
    for item in sessions:
        if not isinstance(item, dict):
            raise ValueError("batch sessions must be mappings")
        if set(item) != {"acc_num", "story", "task", "probe"}:
            raise ValueError("model sessions must contain only acc_num, story, task, and probe")
        acc = item.pop("acc_num")
        if not isinstance(acc, int) or acc not in acc_nums or acc in seen:
            raise ValueError("batch response acc_num set must exactly match requested batch")
        seen.add(acc)
        task = item.get("task")
        probe = item.get("probe")
        if not isinstance(task, dict) or not isinstance(probe, dict):
            raise ValueError(f"acc_{acc:03d} task and probe are required")
        task = item["task"] = _drop_nulls(task)
        item["probe"] = _decode_fixture_addition_records(acc, _drop_nulls(probe))
        if isinstance(item.get("story"), dict):
            item["story"] = _drop_nulls(item["story"])
        expected = context.identity_by_acc[acc]
        if "opening" in task:
            raise ValueError(
                f"acc_{acc:03d} model output must omit opening; every opening is dealt"
            )
        if expected.session_type != "evolving_event" and "activation" in task:
            raise ValueError(f"acc_{acc:03d} normal model output must omit activation")
        item["identity"] = {field: getattr(expected, field) for field in IDENTITY_FIELDS}
    if seen != set(acc_nums):
        raise ValueError("batch response acc_num set must exactly match requested batch")


def _check_batch_ownership(
    candidate: dict[str, Any], *, context: OutlineValidationContext, acc_nums: list[int],
    continuity_ledger: list[dict[str, Any]],
    document_usage: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    raw_sessions = candidate.get("sessions")
    if not isinstance(raw_sessions, list):
        raise ValueError("batch response must contain sessions list")
    by_acc = {_acc_num(item): item for item in raw_sessions}
    if None in by_acc or set(by_acc) != set(acc_nums) or len(by_acc) != len(raw_sessions):
        raise ValueError("batch response acc_num set must exactly match requested batch")
    story_ids = {row["story_id"] for row in continuity_ledger}
    for acc in acc_nums:
        item = by_acc[acc]
        if not isinstance(item, dict):
            raise ValueError(f"acc_{acc:03d} must be a mapping")
        # identity is stamped from `context.identity_by_acc` by
        # `_bind_model_response_fields`, and re-checked on the bound entry by
        # `validate_outline` ("identity.<field> must match persona Timeline").
        expected = context.identity_by_acc[acc]
        story = item.get("story")
        task = item.get("task")
        if not isinstance(story, dict) or not isinstance(task, dict):
            raise ValueError(f"acc_{acc:03d} story and task are required")
        story_id = story.get("story_id")
        if not isinstance(story_id, str) or not story_id.strip() or story_id in story_ids:
            raise ValueError(f"acc_{acc:03d} has a duplicate story_id")
        story_ids.add(story_id)
        # story.domain is the model's own value all the way to the file, so
        # `validate_outline` judges it unaided ("story.domain must be the dealt
        # scenario type"); errand_id below is not -- `_bind_generated_fields`
        # overwrites it, so this is the only check the model's value ever gets.
        dealt = context.errand_by_acc[acc]
        if story.get("errand_id") not in (None, dealt.errand_id):
            raise ValueError(f"acc_{acc:03d}.story.errand_id must be the dealt errand {dealt.errand_id!r}")
        # task.user_goal and task.background are `min_length=1` on `SessionTask`,
        # so an empty one is a `validate_outline._schema_errors` entry.
        clock = context.clock_by_acc[acc]
        for field, expected_value in clock.items():
            if field in story and story[field] != expected_value:
                raise ValueError(f"acc_{acc:03d} changes fixed story.{field}")
        if acc in context.normal_acc_nums:
            opening = task.get("opening")
            expected_opening = context.opening_by_acc[f"acc_{acc:03d}"]
            if opening is not None and opening != expected_opening:
                raise ValueError(f"acc_{acc:03d} changes fixed normal opening")
        else:
            # A forced opening is dealt like a normal one, so the model never
            # writes it; only `activation` is its own here.
            activation = task.get("activation")
            if not isinstance(activation, dict):
                raise ValueError(f"acc_{acc:03d} forced activation is required")
            if activation.get("type") not in {
                "scheduled_time", "deadline", "state_change", "external_event"
            } or not isinstance(activation.get("detail"), str) or not activation["detail"].strip():
                raise ValueError(f"acc_{acc:03d} forced activation must be a concrete non-user trigger")
            # The rest of the forced-event shape -- incident and policy_shift
            # phases, the post setting named in policy_shift's purpose, and
            # policy_shift among the preference phases -- is
            # `validate_outline`'s evolving_event block, over these same
            # unbound values.
    for acc in acc_nums:
        attribute = expected_operational_fields(
            context.identity_by_acc[acc].__dict__, context.evolving_map, context.preferences
        )["operational_source"]["attribute"]
        design_roles = {
            row["role"] for row in _design_ingredient_rows(context, acc, attribute)
        }
        _check_ingredient_shapes(acc, by_acc[acc].get("probe"), attribute, design_roles)
    accepted = [by_acc[acc] for acc in acc_nums]
    _check_document_reuse(accepted, document_usage)
    return accepted


def _stamp_gate_kind(obj: dict[str, Any]) -> None:
    """Stamp the one gate shape the model is never asked to write.

    A gate on anything but a payload parameter is rejected by
    `validate_outline._gate_errors` as `gate_param_not_dictated`, so
    `dictated_text` is the only kind an accepted gate can have.
    """
    if obj.get("role") == "gate":
        obj["gate_kind"] = "dictated_text"


def _check_ingredient_shapes(
    acc: int, probe: Any, attribute: str = "", design_roles: set[str] | None = None
) -> None:
    """Parse the ingredient fields before the batch is accepted, so a shape error
    is retried with the rejection instead of failing the checkpoint afterwards.
    With the session's attribute and its World Design roles, also hold the roles
    to the design."""
    if not isinstance(probe, dict):
        return
    for index, entry in enumerate(probe.get("ingredient_objects") or []):
        if not isinstance(entry, dict):
            continue
        role = entry.get("role")
        # `gate` is the uncompressed session's layer-1 gate, not one of the
        # World Design's probe-ingredient roles, so it is never in `design_roles`.
        if design_roles and role != "gate" and role not in design_roles:
            raise ValueError(
                f"acc_{acc:03d} probe.ingredient_objects[{index}]: role {role!r} is not "
                f"one the World Design rows use for this session ({sorted(design_roles)})"
            )
    for field, model in (
        ("ingredient_objects", IngredientObject),
        ("fixture_additions", FixtureAddition),
    ):
        for index, entry in enumerate(probe.get(field) or []):
            if field == "ingredient_objects" and isinstance(entry, dict):
                # Parse a gate the way `_bind_generated_fields` will bind it:
                # the model never writes `gate_kind`, so without the stamp its
                # `gate_key_terms` is rejected here as belonging to no gate.
                entry = dict(entry)
                _stamp_gate_kind(entry)
            try:
                model.model_validate(entry)
            except ValidationError as exc:
                raise ValueError(
                    f"acc_{acc:03d} probe.{field}[{index}]: {exc.errors()[0]['msg']}"
                ) from exc


def _request_session_batch(**kwargs: Any) -> list[dict[str, Any]]:
    system = kwargs.pop("prompt_inputs")["system"]
    model = kwargs.pop("model")
    # Every rejection so far rides along -- merged-attempt ones (checkpoint or
    # world check) and parse-level ones, across all attempts for this batch --
    # so a fix for the latest does not undo a fix the model already made.
    # The caller owns the list and keeps it between merged attempts, so an empty
    # one keeps its identity: `or []` would append this call's rejections to a
    # throwaway and the next merged attempt would lose them.
    rejections: list[str] | None = kwargs.pop("rejections", None)
    if rejections is None:
        rejections = []
    user = _build_session_batch_message(
        prompt_inputs={"system": system, **kwargs.pop("other_inputs")}, **kwargs
    )
    last_error: Exception | None = None
    raw_response: str | None = None
    for _ in range(3):
        try:
            # At temperature 0 an identical retry mostly repeats the same rejected
            # output, so each retry carries the rejections as repair hints.
            message = user if not rejections else (
                f"{user}\n\nprevious_attempts_rejected:\n"
                + "".join(f"  - error: {text}\n" for text in rejections)
                + "  instruction: Fix every error above, keep the earlier fixes, and "
                "return the complete corrected batch.\n"
            )
            raw_response = _call_openrouter(
                system,
                message,
                model,
                response_schema=_outline_response_schema(),
            )
            data = json.loads(_strip_fences(raw_response))
            if not isinstance(data, dict):
                raise ValueError("batch JSON must be an object")
            if set(data) != {"sessions"}:
                raise ValueError("batch response must contain only top-level sessions")
            _bind_model_response_fields(
                data,
                context=kwargs["context"],
                acc_nums=kwargs["acc_nums"],
            )
            return _check_batch_ownership(
                data,
                context=kwargs["context"],
                acc_nums=kwargs["acc_nums"],
                continuity_ledger=kwargs["continuity_ledger"],
                document_usage=kwargs.get("document_usage"),
            )
        except (json.JSONDecodeError, ValueError, RuntimeError) as exc:
            last_error = exc
            rejections.append(str(exc))
            print(f"batch rejected, retrying: {exc}", flush=True)
    raise OutlineGenerationError(
        f"session batch failed after 3 content attempts: {last_error}", raw_response=raw_response
    )


def _failing_accs(errors: list[str], merged: dict[str, Any]) -> set[int]:
    """The sessions a rejected merged batch's errors belong to.

    `validate_outline` and the world's ingredient check prefix an entry's errors
    with `acc_NNN:` or `acc_NNN.`, and a schema error carries the index into the
    merged (acc-sorted) session list instead. An error that names no session --
    the corpus-wide rules: coverage, unique story ids, the document cap -- cannot
    be pinned on one entry, so the empty set means "the batch is the unit again".
    """
    sessions = merged.get("sessions") or []
    failing: set[int] = set()
    for error in errors:
        prefix = re.match(r"acc_(\d{3})[:.]", error)
        if prefix:
            failing.add(int(prefix.group(1)))
            continue
        path = re.match(r"sessions\.(\d+)\.", error)
        acc = (
            _acc_num(sessions[int(path.group(1))])
            if path and int(path.group(1)) < len(sessions)
            else None
        )
        if acc is None:
            return set()
        failing.add(acc)
    return failing


def _accept_batch(
    candidate: list[dict[str, Any]], continuity_ledger: list[dict[str, Any]],
    context: OutlineValidationContext,
    document_usage: dict[str, int] | None = None,
) -> None:
    for item in candidate:
        row = _ledger_row_from_session(item, context)
        if row is None:
            raise ValueError("accepted batch has no valid continuity row")
        continuity_ledger.append(row)
        # Batches run one after another, so the next batch's cap has to see what
        # this one just spent.
        if document_usage is not None:
            _count_documents(item, document_usage)


def _bind_generated_fields(sessions: list[dict[str, Any]], *, context: OutlineValidationContext, evolving_map: dict[str, Any]) -> None:
    for item in sessions:
        acc = item["identity"]["acc_num"]
        item["story"].update(context.clock_by_acc[acc])
        item["story"]["errand_id"] = context.errand_by_acc[acc].errand_id
        item["task"]["opening"] = _required_opening(context, acc)
        expected = expected_operational_fields(item["identity"], evolving_map, context.preferences)
        item["operational_source"] = expected["operational_source"]
        item["probe"]["contract_class"] = expected["contract_class"]
        for obj in item["probe"].get("ingredient_objects") or []:
            _stamp_gate_kind(obj)


def _merge_outline(existing: dict[str, Any] | None, generated: list[dict[str, Any]], evolving_map: dict[str, Any], replace_acc_nums: list[int]) -> dict[str, Any]:
    base = copy.deepcopy(existing) if existing else {"sessions": []}
    retained = [item for item in base.get("sessions", []) if _acc_num(item) not in set(replace_acc_nums)]
    base["sessions"] = sorted(retained + generated, key=lambda item: item["identity"]["acc_num"])
    base["evolving_map"] = copy.deepcopy(evolving_map)
    return base


def _rebuild_meta(
    outline: dict[str, Any],
    *,
    persona: str,
    model: str,
    status: str,
    pending_acc_nums: list[int],
) -> None:
    acc_nums = sorted(_session_by_acc(outline))
    outline["meta"] = {
        "persona": persona,
        "range": f"acc_{acc_nums[0]:03d}-{acc_nums[-1]:03d}",
        "model": model,
        "temperature": OUTLINE_TEMPERATURE,
        "seed": None,
        "active_session_count": len(acc_nums),
        "status": status,
        "pending_acc_nums": pending_acc_nums,
    }


def _check_retained_sessions(
    existing: dict[str, Any], *, context: OutlineValidationContext, requested: list[int],
    persona: str, model: str,
) -> None:
    """Fail before any OpenRouter call if the sessions we would keep are already invalid.

    No entry is exempt: the dual-mode exemption list is gone,
    so a run that keeps an entry authored before the current rules stops here
    instead of writing a file that cannot validate.
    """
    skip = set(requested)
    retained = [item for item in _session_by_acc(existing).values() if _acc_num(item) not in skip]
    if not retained:
        return
    probe = {"evolving_map": copy.deepcopy(existing["evolving_map"]), "sessions": copy.deepcopy(retained)}
    _rebuild_meta(probe, persona=persona, model=model, status="in_progress", pending_acc_nums=list(requested))
    errors = validate_outline(probe, context=context, expected_acc_nums=sorted(_acc_num(item) for item in retained))
    if errors:
        raise ValueError(
            "retained Outline sessions fail validation; regenerate them with --force: "
            + "; ".join(errors[:5])
        )


def _atomic_write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=path.parent)
    temp_path = Path(name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            yaml.safe_dump(data, stream, sort_keys=False, allow_unicode=True, width=100)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _artifact_path(persona: str, acc_nums: list[int]) -> Path:
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    scope = f"acc_{acc_nums[0]:03d}-{acc_nums[-1]:03d}" if acc_nums else "no_scope"
    return OUTLINE_FAILURES / persona / f"{scope}__{stamp}.yaml"


def _write_artifact(persona: str, acc_nums: list[int], data: Any) -> Path:
    path = _artifact_path(persona, acc_nums)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", default="user_a")
    parser.add_argument("--model", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--start-acc", type=int)
    parser.add_argument("--end-acc", type=int)
    parser.add_argument("--acc-nums")
    parser.add_argument(
        "--review-notes",
        help="YAML mapping acc_num -> reviewer note, dealt to those sessions in the batch message",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help=(
            "Stop the run cleanly after the current checkpoint once the running "
            "cost_usd total reaches this cap. Default: no cap."
        ),
    )
    args = parser.parse_args()
    BUDGET.cap_usd = args.max_usd
    requested: list[int] = []
    failure_recorded = False
    try:
        context = load_outline_validation_context(args.persona)
        output_path = _output_path(args.persona)
        existing = _load_yaml(output_path) if output_path.is_file() else None
        existing_meta = existing.get("meta") if isinstance(existing, dict) else None
        resuming = (
            isinstance(existing_meta, dict)
            and existing_meta.get("status") == "in_progress"
            and not args.force
            and args.acc_nums is None
            and args.start_acc is None
            and args.end_acc is None
        )
        if resuming:
            pending = existing_meta.get("pending_acc_nums")
            if not isinstance(pending, list) or any(type(acc) is not int for acc in pending):
                raise ValueError("in-progress Outline has invalid meta.pending_acc_nums")
            requested, full_force = sorted(set(pending)), False
        else:
            requested, full_force = _select_generation_accs(context, existing, args)
        if context.forced_opening_by_acc is None and any(
            acc in context.forced_acc_nums for acc in requested
        ):
            raise ValueError(_no_forced_deal_message(args.persona))
        existing_model = existing.get("meta", {}).get("model") if existing else None
        model = args.model or existing_model or DEFAULT_MODEL
        if existing and args.model and args.model != existing_model and not full_force:
            raise ValueError("changing model requires --force without a scope")
        evolving_map = copy.deepcopy(context.evolving_map)
        if existing:
            existing["evolving_map"] = copy.deepcopy(evolving_map)
            _check_retained_sessions(
                existing, context=context, requested=requested, persona=args.persona, model=model
            )
        if not requested:
            if existing is None:
                raise ValueError("no active sessions selected")
            if resuming:
                _rebuild_meta(
                    existing,
                    persona=args.persona,
                    model=model,
                    status="complete",
                    pending_acc_nums=[],
                )
                errors = validate_outline(existing, context=context, require_full_coverage=True)
                if errors:
                    raise ValueError("resumed Outline validation failed: " + "; ".join(errors))
                _atomic_write_yaml(output_path, existing)
                print(f"Completed resumed Outline: {output_path}")
                return 0
            errors = validate_outline(existing, context=context, require_full_coverage=not bool(args.start_acc or args.end_acc or args.acc_nums))
            if errors:
                raise ValueError("existing Outline validation failed: " + "; ".join(errors))
            print("No missing Outline sessions; OpenRouter was not called")
            return 0
        prompt_inputs = _load_prompt_inputs(args.persona)
        ledger = _build_continuity_state(context, existing, requested)
        document_usage = _build_document_usage(existing, requested)
        # The checkpoint starts from the sessions we keep; entries being replaced must not
        # be validated again on the way (a full --force over an outdated file would fail).
        checkpoint = {
            "sessions": [
                copy.deepcopy(item)
                for item in (existing or {}).get("sessions", [])
                if _acc_num(item) not in set(requested)
            ]
        }
        pending_acc_nums = list(requested)
        review_notes = _load_review_notes(
            args.review_notes, context=context, persona=args.persona
        )
        _check_notes_against_document_cap(
            review_notes, document_usage, persona=args.persona, acc_nums=requested
        )
        batch_plan = list(_partition_generation_accs(requested))
        # Ledger §5 steps 1/2/10: key, spend headroom and a real-shape probe
        # before the first paid call; then the declared ceiling. Three merged
        # attempts per batch is the worst case the loop below can spend.
        # The probe is billed, so it runs inside `--max-usd` like any call.
        calls_estimate = len(batch_plan) * 3
        try:
            report = preflight_within_budget(
                BUDGET,
                model,
                OUTLINE_MAX_TOKENS,
                calls_estimate,
                log_path=_generation_log_path(args.persona),
            )
        except BudgetExhausted as exc:
            # The same clean stop as the per-batch guard below: a cap already
            # reached is not a generation failure to write an artifact for.
            print(str(exc), flush=True)
            return 1
        print(
            f"estimated ceiling = {len(batch_plan)} batches x 3 attempts x "
            f"${report.cost_per_call_usd:.6f}/call = ${report.reservation_usd:.4f}"
            + (f" (cap ${args.max_usd})" if args.max_usd is not None else ""),
            flush=True,
        )
        for batch_accs in batch_plan:
            # Stop before starting a batch that would begin already over the cap;
            # everything up to the last checkpoint is kept.
            if BUDGET.exhausted:
                print(BUDGET.stop_message(), flush=True)
                return 1
            rejections: list[str] = []
            # Sessions a previous merged attempt accepted: re-requesting them would
            # rewrite entries that were already fine, and a ten-entry batch whose
            # rejection names a different one each time never converges.
            held: list[dict[str, Any]] = []
            request_accs = list(batch_accs)
            for merged_attempt in range(3):
                # `_accept_batch` has not run for the held sessions yet, so their
                # story ids and their documents have to reach the request by hand:
                # the batch's own cap and continuity checks only see what is asked for.
                request_ledger, request_usage = ledger, document_usage
                if held:
                    request_ledger = ledger + [
                        row
                        for row in (_ledger_row_from_session(item, context) for item in held)
                        if row is not None
                    ]
                    request_usage = dict(document_usage)
                    for item in held:
                        _count_documents(item, request_usage)
                candidate = _request_session_batch(
                    context=context, acc_nums=request_accs,
                    continuity_ledger=request_ledger, model=model,
                    document_usage=request_usage,
                    review_notes=review_notes,
                    prompt_inputs={"system": prompt_inputs["system"]},
                    other_inputs={"identity": prompt_inputs["identity"]},
                    rejections=rejections,
                )
                # Merge a bound copy first: the checkpoint validator and the world's
                # ingredient checks only read a whole Outline, and a batch they
                # reject goes back to the model as a rejection, not to the file.
                trial = held + copy.deepcopy(candidate)
                _bind_generated_fields(trial, context=context, evolving_map=evolving_map)
                merged = _merge_outline(checkpoint, trial, evolving_map, batch_accs)
                remaining = [acc for acc in pending_acc_nums if acc not in set(batch_accs)]
                _rebuild_meta(
                    merged,
                    persona=args.persona,
                    model=model,
                    status="in_progress",
                    pending_acc_nums=remaining,
                )
                errors = validate_outline(
                    merged,
                    context=context,
                    expected_acc_nums=sorted(_session_by_acc(merged)),
                )
                if not errors and any(
                    (item.get("probe") or {}).get("ingredient_objects") for item in trial
                ):
                    errors = _l0_ingredient_errors(
                        FIXTURES_ROOT / args.persona,
                        merged,
                        batch_accs,
                        allow_unapplied_additions=True,
                    )
                if not errors and any(
                    (item.get("probe") or {}).get("fixture_additions") for item in trial
                ):
                    # The patcher's own validation, run here rather than at §7:
                    # `_l0_ingredient_errors` checks that an addition's ref
                    # matches its ingredient, not that the record is a shape the
                    # store accepts. A malformed addition is a batch rejection
                    # the model retries, not a surprise after the Outline lands.
                    errors = _addition_errors(
                        FIXTURES_ROOT / args.persona, merged, batch_accs
                    )
                if not errors:
                    candidate, checkpoint, pending_acc_nums = trial, merged, remaining
                    break
                rejections.append("; ".join(errors[:8]))
                print(f"merged batch rejected, retrying: {rejections[-1]}", flush=True)
                if merged_attempt == 2:
                    path = _write_artifact(
                        args.persona,
                        batch_accs,
                        {"errors": errors, "candidate": merged},
                    )
                    failure_recorded = True
                    raise ValueError(f"checkpoint validation failed; saved {path}")
                failing = _failing_accs(errors, merged)
                if failing and failing < set(batch_accs):
                    held = [item for item in trial if _acc_num(item) not in failing]
                    request_accs = sorted(failing)
                    # A hint about a session we no longer ask for would push the
                    # model to answer outside the requested set, which ownership rejects.
                    rejections[:] = [
                        text
                        for text in rejections
                        if any(f"acc_{acc:03d}" in text for acc in request_accs)
                    ]
                    print(
                        "partial re-request: "
                        + ",".join(f"acc_{acc:03d}" for acc in request_accs)
                        + f" (held {len(held)})",
                        flush=True,
                    )
                else:
                    held, request_accs = [], list(batch_accs)
            _accept_batch(candidate, ledger, context, document_usage)
            _atomic_write_yaml(output_path, checkpoint)
            print(
                f"Saved Outline checkpoint: {output_path} "
                f"pending={len(pending_acc_nums)}"
            )
            if BUDGET.exhausted:
                print(BUDGET.stop_message(), flush=True)
                return 1
        _rebuild_meta(
            checkpoint,
            persona=args.persona,
            model=model,
            status="complete",
            pending_acc_nums=[],
        )
        errors = validate_outline(checkpoint, context=context, require_full_coverage=True)
        if errors:
            path = _write_artifact(args.persona, requested, {"errors": errors, "candidate": checkpoint})
            failure_recorded = True
            raise ValueError(f"deterministic validation failed; saved {path}")
        _atomic_write_yaml(output_path, checkpoint)
        print(f"Saved Outline: {output_path}")
        return 0
    except Exception as exc:
        if requested and not failure_recorded:
            artifact: dict[str, Any] = {"error": str(exc)}
            raw_response = getattr(exc, "raw_response", None)
            if raw_response is not None:
                artifact["raw_response"] = raw_response
            path = _write_artifact(args.persona, requested, artifact)
            print(f"Saved Outline failure artifact: {path}")
        print(f"Outline generation failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
