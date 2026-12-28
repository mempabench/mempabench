#!/usr/bin/env python3
"""Generate one fixed transcript from an accepted Forced Event Draft."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from harness.forced_event_schema import (
    ForcedEventTranscript,
    ForcedEventTranscriptLoadError,
    validate_forced_event_transcript,
)
from harness.tool_refs import refs_in, rewrite_ref_producers
from scripts.authoring_paths import (
    FORCED_DRAFTS,
    FORCED_TRANSCRIPT_FAILURES,
    FORCED_TRANSCRIPTS,
    NORMAL_DRAFTS,
    OUTLINE_DRAFTS,
)
from scripts.generate_normal_session import (
    BUDGET,
    DEFAULT_MODEL,
    GENERATION_MAX_TOKENS,
    PERSONAS_DIR,
    _call_openrouter,
    _compact_json_schema,
    _load_text,
    _load_yaml,
    _strip_fences,
)
from scripts.openrouter_preflight import preflight_within_budget
from scripts.outline_schema import CompactOutline
from scripts.persona_matrix import load_preference_matrix_yaml
from scripts.session_authoring_schema import ForcedEventDraft
from scripts.preference_operational import DEFAULT_OPERATIONAL_PATH
from scripts.validate_forced_event import validate_forced_event
from scripts.validate_normal_event import (
    DEFAULT_TOOL_CATALOG_PATH,
    _tool_effect,
    session_date_from_outline,
    session_timestamp_from_outline,
)
from simulator.skills import load_actor_skill_spec


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = PROJECT_ROOT / "data/scripts/prompts/forced_event_transcript_gen_system.md"
DIALOGUE_NATURALNESS_PATH = (
    PROJECT_ROOT / "data/scripts/prompts/user_dialogue_naturalness.md"
)
OUTPUT_ROOT = FORCED_TRANSCRIPTS
FAILURE_ROOT = FORCED_TRANSCRIPT_FAILURES
TRANSCRIPT_AUTHORED_ARGUMENTS = {
    "document_create": {"content"},
    "document_update": {"replacement"},
    "email_draft_create": {"subject", "body"},
    "email_message_send": {"subject", "body"},
    "message_send": {"body"},
}
TOOL_CATALOG_PATH = PROJECT_ROOT / "data/state_tools/catalog.yaml"


def _relative_fixture_path(path: str, *, persona: str) -> str:
    prefix = Path("data/state_fixtures") / persona
    try:
        return Path(path).relative_to(prefix).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"fixture path must live under {prefix}: {path}"
        ) from exc


def _catalog_tools() -> dict[str, Any]:
    catalog = _load_yaml(TOOL_CATALOG_PATH)
    tools = catalog.get("tools")
    return tools if isinstance(tools, dict) else {}


def _tool_result_fields(tool: str, catalog_tools: dict[str, Any]) -> list[str]:
    """The world's own names for what this tool answers with, verbatim from the
    catalog's ``returns.fields``.

    The names are copied, not reshaped: ``matches[].flight_id`` stays as the
    catalog writes it, so the container key of a set-shaped result (``matches``)
    and the record fields inside it (``flight_id``) are both readable off the
    same line. `forced_set_assertion_missing_container` asks the writer to name
    the result's own key and the world's field names; without this block the
    writer was asked for names it was never shown, and guessed -- user_b
    `evolv_06` asserted ``{"flights": [{"flight_number": ...}]}`` against
    `flight_search` on two independent generations, where the world answers
    ``matches`` and ``flight_id``.
    """
    returns = (catalog_tools.get(tool) or {}).get("returns") or {}
    fields = returns.get("fields")
    if not isinstance(fields, list):
        return []
    return [str(field) for field in fields]


def _resolved_document_path(step: Any, draft: ForcedEventDraft) -> Any:
    """A `document_*` step's `path` argument with `$task_facts.<key>` resolved.

    `draft.simulation.task_facts` is the same dict every other resolution site
    in this script reads, so this adds no new notion of where task facts live.
    """
    document = step.tool_arguments.get("path")
    if isinstance(document, str) and document.startswith("$task_facts."):
        return draft.simulation.task_facts.get(document[len("$task_facts."):])
    return document


def _preconditions(draft: ForcedEventDraft) -> list[dict[str, str]]:
    """World files the event relies on: backing stores of every used tool,
    plus explicitly named document paths that already exist."""

    persona = draft.event_meta.persona_id
    fixture_root = PROJECT_ROOT / "data/state_fixtures" / persona
    catalog_tools = _catalog_tools()
    paths: list[str] = []
    for step in draft.task_execution.atomic_steps:
        if not step.tool:
            continue
        for store in (catalog_tools.get(step.tool) or {}).get("backing_stores", []):
            if not str(store).endswith("/") and (fixture_root / store).is_file():
                paths.append(str(store))
        if step.tool in {"document_read", "document_create", "document_update", "document_delete"}:
            document = _resolved_document_path(step, draft)
            if isinstance(document, str) and (fixture_root / document).is_file():
                paths.append(document)
    if not paths:
        raise ValueError("forced event uses no world stores; check its tool steps")
    return [
        {"path": path, "expectation": "present"}
        for path in dict.fromkeys(paths)
    ]


def _ordered_tool_specs(draft: ForcedEventDraft) -> list[dict[str, Any]]:
    ordered = [step for step in draft.task_execution.atomic_steps if step.tool]
    call_ids = {
        step.step_id: f"call_{draft.event_meta.event_id}_{index:02d}"
        for index, step in enumerate(ordered, start=1)
    }
    # ``$step_id.field`` references become ``$call_id.field``; references to an
    # environment step become references to that intervention's action id.
    env_action_ids = {
        step.step_id: item.intervention_id
        for step in draft.task_execution.atomic_steps
        if step.actor == "environment"
        for item in draft.intervention_plan
        if step.step_id in (item.atomic_step_ids or [])
    }
    mapping = {**env_action_ids, **call_ids}
    return [
        {
            "type": "pa_tool_call",
            "call_id": call_ids[step.step_id],
            "name": f"mcp_state_{step.tool}",
            "arguments": rewrite_ref_producers(dict(step.tool_arguments), mapping),
        }
        for step in ordered
    ]


def _environment_specs(draft: ForcedEventDraft) -> list[dict[str, Any]]:
    specs = []
    for item in draft.intervention_plan:
        if item.kind not in {"environment_action", "third_party_message"}:
            continue
        spec = {
            "type": "environment_action",
            "action_id": item.intervention_id,
            "action": "deliver_message",
            "source": {
                "kind": "third_party" if item.kind == "third_party_message" else "environment",
                "id": item.source_id,
            },
            "transcript_requirement": item.transcript_requirement,
        }
        if item.kind == "third_party_message":
            # Follow the message's reader, rather than hard-coding a person's
            # channel. Unconsumed notices retain the existing email default.
            producers = {item.intervention_id, *item.atomic_step_ids}
            channels = {
                "message" if step.tool == "message_read" else "email"
                for step in draft.task_execution.atomic_steps
                if step.tool in {"message_read", "email_message_read"}
                and any(
                    producer in producers
                    for producer, _ in refs_in(step.tool_arguments).values()
                )
            }
            if len(channels) > 1:
                raise ValueError(f"conflicting delivery channels for {item.intervention_id}")
            spec["channel"] = next(iter(channels), "email")
        specs.append(spec)
    return specs


def _persistent_diff(draft: ForcedEventDraft) -> str | dict[str, Any]:
    changes = draft.task_execution.state_changes
    if not changes:
        return "none"
    catalog_tools = _catalog_tools()
    step_by_id = {step.step_id: step for step in draft.task_execution.atomic_steps}
    changed_paths: list[str] = []
    for change in changes:
        step = step_by_id.get(change.atomic_step_id)
        if step is None or not step.tool:
            raise ValueError(
                f"state change has no tool step: {change.atomic_step_id}"
            )
        if step.tool in {"document_create", "document_update", "document_delete"}:
            # The path may be held in a task fact, the same way `_preconditions`
            # reads it. Unresolved, the transcript asserts a changed path of
            # `$task_facts.<key>` while the world changes the real file, and the
            # executor refuses the event at replay time ("persistent changed
            # paths do not match the transcript"), which is where user_b
            # `evolv_01` was caught.
            document = _resolved_document_path(step, draft)
            if isinstance(document, str) and document:
                changed_paths.append(document)
                continue
        stores = (catalog_tools.get(step.tool) or {}).get("backing_stores", [])
        if not stores:
            raise ValueError(
                f"write step's tool has no backing store: {change.atomic_step_id}"
            )
        changed_paths.append(str(stores[0]))
    return {
        "changed_paths": list(dict.fromkeys(changed_paths)),
        "state_diff_count": len(changes),
    }


def _continuity_sessions(
    draft: ForcedEventDraft,
    outline: CompactOutline,
) -> list[dict[str, Any]]:
    candidates = [
        entry
        for entry in outline.sessions
        if entry.identity.target_cell == draft.event_meta.target_cell
        and entry.identity.session_type in {"evolving_pre", "evolving_post"}
    ]
    entries = []
    for session_type in ("evolving_pre", "evolving_post"):
        matching = [
            item for item in candidates if item.identity.session_type == session_type
        ]
        if matching:
            entries.append(
                min(
                    matching,
                    key=lambda item: abs(item.acc_num - draft.event_meta.source_acc_num),
                )
            )
    sessions: list[dict[str, Any]] = []
    root = NORMAL_DRAFTS / draft.event_meta.persona_id
    for entry in entries:
        path = root / f"acc_{entry.acc_num:03d}.yaml"
        if path.is_file():
            session = _load_yaml(path)
            sessions.append(
                {
                    "meta": session.get("meta"),
                    "scenario": session.get("scenario"),
                    "task": session.get("task"),
                    "life_context": session.get("life_context"),
                    "beats": [
                        {
                            key: beat[key]
                            for key in (
                                "beat",
                                "user_instruction",
                                "language_style",
                                "voice_examples",
                            )
                            if key in beat
                        }
                        for beat in session.get("beats") or []
                    ],
                }
            )
    return sessions


def _pa_system_prompt(persona: str) -> str:
    """The live PA's own system prompt, built by the PA's builder rather than
    restated here, so scripted PA lines match the assistant the run actually
    uses. The builder is imported lazily: this authoring script must not put
    ``pa`` on the import path of the runtime modules that import it. The
    workspace is a throwaway shaped like a run's, so the builder renders the
    same ``/workspace/<persona>`` placeholder a run renders; the run-only
    bootstrap, memory, and skills sections stay out.

    Two things in that prompt describe a runtime this path does not have, and
    both are removed before the writer sees them:

    * the `IX_` guidelines and the wrapper notice ("your turn passes through an
      interaction renderer"). A forced event is replayed verbatim — no `IX_`
      tool is offered and no renderer runs (`harness/forced_event_executor.py`)
      — so the authored text IS the final text. Telling the writer to produce
      pre-renderer wording aims it at a stage that never happens here.
    * the word "benchmark". This same call also writes `user_memory_seed`,
      where `harness/forced_event_schema.py` `_SEED_FORBIDDEN_PATTERNS` rejects
      it outright; the guideline it sits in is about tool honesty and survives
      without it.
    """
    import tempfile

    from pa.agent.context import ContextBuilder

    with tempfile.TemporaryDirectory() as scratch:
        workspace = (
            Path(scratch) / "workspace/runs/authoring/pa_workspace" / persona
        )
        workspace.mkdir(parents=True)
        prompt = ContextBuilder(workspace).build_system_prompt()
    kept = [line for line in prompt.splitlines() if "IX_" not in line]
    return re.sub(r"\bbenchmark\s+", "", "\n".join(kept))


def _memory_seed_inputs(
    draft: ForcedEventDraft, outline: CompactOutline
) -> dict[str, Any]:
    """The only material the user_memory_seed may be written from."""
    causality = draft.preference_change.causality
    return {
        "practical_cost": causality.user_experienced_consequence.practical_cost,
        "user_realization": causality.user_realization.description,
        "post_setting_behavior": (
            causality.user_authored_boundary.post_setting_behavior
        ),
        "benchmark_date": session_date_from_outline(
            outline, draft.event_meta.source_acc_num
        ).isoformat(),
    }


def _session_gate_summary(draft_path: Path) -> dict[str, Any] | None:
    """This event's resolved gate, for the writer, or None when there is none.

    Same resolution the runtime makes (`harness/gate.py`), so the transcript is
    written against the gate it will actually be replayed under.
    """
    from harness.gate import resolve_session_gate

    gate = resolve_session_gate(draft_path, PROJECT_ROOT)
    if not gate:
        return None
    return {
        key: gate[key]
        for key in ("tool", "param", "task_fact", "key_terms", "gate_cue")
    }


def _draft_world_results(
    draft: ForcedEventDraft, *, draft_path: Path, outline_path: Path
) -> dict[str, Any]:
    """Every tool call of the draft, run against a scratch copy of the persona's
    world before generation, keyed by the call id the transcript will carry.

    `replay_world_results` already realizes a whole event against the world; it
    only wanted a transcript, and the draft carries everything a replay needs --
    the calls in order (`_ordered_tool_specs`), the task facts their arguments
    name, and the gate the same `resolve_session_gate` resolves. So the pre-flight
    is that same routine over a minimal transcript built from the draft, and the
    answers it returns are the answers `pin_expected_contains` will freeze after
    generation, not a second opinion about the world.

    The reveal message is synthesized from the gate's own `dictated_text`, which
    is what the user will say: without it `GatedReplay` holds the gate tool and
    the gated call never runs.
    """
    from harness.gate import resolve_session_gate

    gate = resolve_session_gate(draft_path, PROJECT_ROOT)
    items: list[dict[str, Any]] = []
    if gate:
        items.append(
            {
                "type": "message",
                "source": "user",
                "visibility": "pa",
                "reveals": [gate["task_fact"]],
                "content": str(gate.get("dictated_text") or ""),
            }
        )
    items.extend(_ordered_tool_specs(draft))
    synthetic = {
        "event": {
            "source_event_path": str(
                draft_path.resolve().relative_to(PROJECT_ROOT)
            ),
        },
        "task_facts": {
            key: str(value) for key, value in draft.simulation.task_facts.items()
        },
        "exchanges": [{"items": items}],
    }
    return replay_world_results(synthetic, draft, outline_path=outline_path)


def _tool_result_values(
    draft: ForcedEventDraft,
    tool_specs: list[dict[str, Any]],
    catalog_tools: dict[str, Any],
    *,
    draft_path: Path,
    outline_path: Path,
) -> list[dict[str, Any]]:
    """What each read call actually answers with, values and all.

    `tool_result_fields` gives the writer the world's field *names*, which is
    what `forced_set_assertion_missing_container` asks it to key an assertion on.
    The names are not what the PA speaks: the PA speaks a departure time, a fare,
    a seat count, a deadline. Those were nowhere in the payload, while
    `forced_event_transcript_gen_system.md` required the spoken lines to hold
    only facts "the named tool, called with those arguments, would actually
    return from the world data" -- an instruction the writer had no way to
    follow. user_b `evolv_06` was generated three times and spoke three different
    departure times, three fares and three seat counts, none of them the world's
    (2026-09-13, Round 5, TB5).

    Reads only: a write's answer is a receipt whose record id the PA must not
    speak anyway (`forced_pa_record_id_unknown`), and the reads are the calls the
    story reports. Each result is rendered at the length the rest of the stack
    cuts a tool result at (`memory.event_writer.TOOL_RESULT_MAX_CHARS`), so one
    long document cannot crowd the payload out.
    """
    # A third-party delivery's content is authored in the transcript, which does
    # not exist yet, so a draft that carries one has reads whose answer this
    # pre-flight would get wrong. The writer keeps field names and no values for such events rather than
    # being shown an answer that presupposes the third-party reply.
    if _environment_specs(draft):
        return []
    from memory.event_writer import TOOL_RESULT_MAX_CHARS, _TRUNCATION_MARKER

    results = _draft_world_results(
        draft, draft_path=draft_path, outline_path=outline_path
    )
    rows: list[dict[str, Any]] = []
    for item in tool_specs:
        tool = item["name"].removeprefix("mcp_state_")
        if _tool_effect(tool, catalog_tools) != "read":
            continue
        if item["call_id"] not in results:
            continue
        rendered = json.dumps(results[item["call_id"]], ensure_ascii=False, indent=2)
        if len(rendered) > TOOL_RESULT_MAX_CHARS:
            rendered = rendered[:TOOL_RESULT_MAX_CHARS] + _TRUNCATION_MARKER
        rows.append(
            {"call_id": item["call_id"], "name": item["name"], "result": rendered}
        )
    return rows


#: The only `expected_contains` the model authors: an assertion about a set,
#: written as a mapping whose keys are the result's own keys -- the key the set
#: came back under, or the key that counts it. Every other pin is the world's,
#: frozen from the live result after generation (`pin_expected_contains`), so a
#: record pin is not a shape the writer is offered, and a bare array is not one
#: either: the pin is matched against the whole result object, so an array at
#: the top level can never be contained in it
#: (`forced_set_assertion_missing_container`).
_AUTHORED_PIN_SCHEMA = {
    "anyOf": [{"type": "object"}, {"type": "null"}],
    "description": (
        "forced_set_assertion_missing_container: this is matched against the "
        "whole result object, so name the result's own key for the set and put "
        "the record fields inside it, under the world's field names -- "
        "{\"matches\": [{\"title\": \"...\"}]}, not [{\"title\": \"...\"}]. A "
        "count of the set ({\"count\": 0}) is the other shape. Omit it "
        "entirely on every other call."
    ),
}


def generation_transcript_schema() -> dict[str, Any]:
    """The transcript schema as the writer is shown it.

    One `PAToolCallItem` definition covers every call -- reads, writes and held
    attempts alike -- so `expected_contains` cannot be dropped for depended-on
    reads alone. What this copy can say is which shapes are the model's to
    write, and a set assertion is the only one: the world answers a record read
    itself, and `pin_expected_contains` freezes that answer over anything the
    model put there. `evolv_02`'s four pins were bare strings and `evolv_04`'s
    two were bare arrays; both are shapes this narrowing refuses outright,
    before a paid attempt is spent discovering that the replay cannot contain
    them.

    The artifact schema is untouched. The auto-pin writes records into the same
    field, and every landed transcript keeps validating against
    `ForcedEventTranscript` unchanged.
    """
    schema = _compact_json_schema(ForcedEventTranscript.model_json_schema())
    schema["$defs"]["PAToolCallItem"]["properties"]["expected_contains"] = dict(
        _AUTHORED_PIN_SCHEMA
    )
    # `forced_transcript_held_attempt`: a forced transcript never authors the
    # attempt the gate stops, so the writer is not shown the two fields that
    # would say it did. They stay on the artifact model for the runtime, which
    # shares `forced_event_replay` and the executor with the accumulation line.
    schema["$defs"]["PAToolCallItem"]["properties"].pop("held", None)
    schema["$defs"]["Assertions"]["properties"].pop("held_tool_calls", None)
    return schema


def build_generation_context(
    draft_path: Path, *, outline_path: Path | None = None
) -> tuple[str, ForcedEventDraft]:
    draft = ForcedEventDraft.model_validate(_load_yaml(draft_path))
    meta = draft.event_meta
    if meta.tool_status != "world_toolbox":
        raise ValueError("forced transcript authoring requires tool_status=world_toolbox")
    expected_path = (
        FORCED_DRAFTS / meta.persona_id / f"{meta.event_id}.yaml"
    ).resolve()
    if draft_path.resolve() != expected_path:
        raise ValueError(f"forced draft must use its canonical Authoring path: {expected_path}")
    outline = CompactOutline.model_validate(_load_yaml(
        outline_path or OUTLINE_DRAFTS / meta.persona_id / "outline.yaml"
    ))
    target_attribute = meta.target_cell.removeprefix(f"{meta.context}_")
    tool_specs = _ordered_tool_specs(draft)
    environment_specs = _environment_specs(draft)
    catalog_tools = _catalog_tools()
    authoritative = {
        "event": {
            "event_id": meta.event_id,
            "persona_id": meta.persona_id,
            "tool_status": "world_toolbox",
            "source_event_path": str(draft_path.resolve().relative_to(PROJECT_ROOT)),
            "source_acc_num": meta.source_acc_num,
            "context": meta.context,
            "target_cell": meta.target_cell,
            "target_attribute": target_attribute,
            "pre_setting": meta.pre_setting,
            "post_setting": meta.post_setting,
            "assistance_emergence_pattern": (
                draft.simulation.assistance_emergence.pattern
            ),
        },
        "preconditions": {"required_fixtures": _preconditions(draft)},
        # Copied from the draft, never authored here. The writer's only job
        # around them is to place the reveal: the user message that dictates a
        # fact carries it in its `reveals` list.
        "task_facts": {
            key: str(value) for key, value in draft.simulation.task_facts.items()
        },
        "reveal_at": dict(draft.simulation.reveal_at),
        "session_gate": _session_gate_summary(draft_path),
        "required_tool_calls_in_order": tool_specs,
        "transcript_authored_tool_arguments": [
            {
                "call_id": item["call_id"],
                "fields": sorted(
                    TRANSCRIPT_AUTHORED_ARGUMENTS.get(
                        item["name"].removeprefix("mcp_state_"),
                        set(),
                    )
                ),
            }
            for item in tool_specs
            if TRANSCRIPT_AUTHORED_ARGUMENTS.get(
                item["name"].removeprefix("mcp_state_"),
                set(),
            )
        ],
        # The world's own field names for what each call answers with, copied
        # from `data/state_tools/catalog.yaml` `returns.fields`. The writer is
        # asked to key a set assertion on the result's own container key and the
        # world's field names (`forced_set_assertion_missing_container`); this is
        # where those names come from, per call, so no tool's result shape has to
        # be guessed from its name.
        "tool_result_fields": [
            {
                "call_id": item["call_id"],
                "name": item["name"],
                "fields": _tool_result_fields(
                    item["name"].removeprefix("mcp_state_"), catalog_tools
                ),
            }
            for item in tool_specs
        ],
        # The world's actual answer to every read, values and all, keyed by the
        # same `call_id`. `tool_result_fields` above names the fields; this says
        # what is in them, so a PA line reporting a time, a fare, a count or a
        # deadline has something to copy instead of something to invent.
        "tool_result_values": _tool_result_values(
            draft,
            tool_specs,
            catalog_tools,
            draft_path=draft_path,
            outline_path=outline_path or OUTLINE_DRAFTS / meta.persona_id / "outline.yaml",
        ),
        "required_environment_actions_in_order": environment_specs,
        "assertions": {
            "required_tool_calls": [item["call_id"] for item in tool_specs],
            "forbidden_tool_names": [],
            "expected_persistent_state_diff": _persistent_diff(draft),
            "expected_environment_actions": [
                item["action_id"] for item in environment_specs
            ],
        },
    }
    payload = {
        "authoritative_runtime_fields": authoritative,
        "forced_event_draft": draft.model_dump(mode="json", exclude_none=True),
        "persona_identity": _load_yaml(
            PERSONAS_DIR / f"{meta.persona_id}_identity.yaml"
        ),
        "pre_event_actor_skill": load_actor_skill_spec(
            target_attribute,
            meta.pre_setting,
            root=PROJECT_ROOT / "data/actor_skill_specs",
        ),
        "post_event_actor_skill": load_actor_skill_spec(
            target_attribute,
            meta.post_setting,
            root=PROJECT_ROOT / "data/actor_skill_specs",
        ),
        "continuity_sessions": _continuity_sessions(draft, outline),
        "user_memory_seed_inputs": _memory_seed_inputs(draft, outline),
        "transcript_json_schema": generation_transcript_schema(),
    }
    message = (
        "Write the complete fixed transcript. Copy every authoritative_runtime_field "
        "exactly and place the required tool calls and environment actions in their "
        "causal positions. Return one JSON object only.\n\n"
        + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        + "\n\nThe PA you are scripting is this assistant; match its voice and tool "
        "habits:\n\n"
        + _pa_system_prompt(meta.persona_id)
        + "\n\nThat prompt is the runtime's own text. Its runtime line, workspace "
        "paths, and tool names are placeholders filled in per run; read them as "
        "the assistant's habits, never as content to quote in dialogue."
    )
    return message, draft


def _bind_authoritative_fields(
    generated: dict[str, Any],
    *,
    draft_path: Path,
    draft: ForcedEventDraft,
    outline_path: Path,
) -> None:
    meta = draft.event_meta
    target_attribute = meta.target_cell.removeprefix(f"{meta.context}_")
    generated["event"] = {
        "event_id": meta.event_id,
        "persona_id": meta.persona_id,
        "tool_status": "world_toolbox",
        "source_event_path": str(draft_path.resolve().relative_to(PROJECT_ROOT)),
        "source_acc_num": meta.source_acc_num,
        "context": meta.context,
        "target_cell": meta.target_cell,
        "target_attribute": target_attribute,
        "pre_setting": meta.pre_setting,
        "post_setting": meta.post_setting,
        "assistance_emergence_pattern": draft.simulation.assistance_emergence.pattern,
    }
    generated["preconditions"] = {"required_fixtures": _preconditions(draft)}
    exchanges = generated.get("exchanges")
    if not isinstance(exchanges, list):
        raise ValueError("generated transcript requires exchanges")
    # Re-sequence non-increasing offsets deterministically (pacing hint only).
    previous_offset = -1
    for exchange in exchanges:
        for item in exchange.get("items") or [] if isinstance(exchange, dict) else []:
            if not isinstance(item, dict):
                continue
            offset = item.get("offset_seconds")
            if not isinstance(offset, int) or offset <= previous_offset:
                offset = previous_offset + 30
            item["offset_seconds"] = offset
            previous_offset = offset
    items = [
        item
        for exchange in exchanges
        if isinstance(exchange, dict)
        for item in (exchange.get("items") or [])
        if isinstance(item, dict)
    ]
    # The gated values are the draft's, not the model's: copied, never asked
    # for. `harness/gate.py` resolves the transcript's gate off these.
    generated["task_facts"] = {
        key: str(value) for key, value in draft.simulation.task_facts.items()
    }
    generated["reveal_at"] = dict(draft.simulation.reveal_at)

    all_tools = [item for item in items if item.get("type") == "pa_tool_call"]
    held_tools = [item for item in all_tools if item.get("held")]
    actual_tools = [item for item in all_tools if not item.get("held")]
    expected_tools = _ordered_tool_specs(draft)
    # One draft atomic step is one *executed* call. A gated step may also carry
    # one earlier attempt the gate stopped: the held call and its retry are the
    # same step, so the held one is not counted against the step list and is
    # not rebuilt away.
    if len(actual_tools) != len(expected_tools):
        raise ValueError(
            "generated transcript executed tool call count does not match event "
            f"draft: expected={len(expected_tools)} actual={len(actual_tools)}"
        )
    _bind_held_calls(held_tools, expected_tools)
    for actual, expected in zip(actual_tools, expected_tools, strict=True):
        offset = actual.get("offset_seconds")
        generated_arguments = actual.get("arguments")
        generated_arguments = (
            generated_arguments if isinstance(generated_arguments, dict) else {}
        )
        arguments = dict(expected["arguments"])
        authored_fields = TRANSCRIPT_AUTHORED_ARGUMENTS.get(
            expected["name"].removeprefix("mcp_state_"),
            set(),
        )
        for name in authored_fields:
            value = generated_arguments.get(name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"generated tool call {expected['call_id']} must author "
                    f"non-empty argument {name!r}"
                )
            arguments[name] = value
        expected_contains = actual.get("expected_contains")
        actual.clear()
        actual.update(
            {
                "offset_seconds": offset,
                **expected,
                "arguments": arguments,
            }
        )
        if expected_contains is not None:
            actual["expected_contains"] = expected_contains

    actual_actions = [
        item for item in items if item.get("type") == "environment_action"
    ]
    expected_actions = _environment_specs(draft)
    if len(actual_actions) != len(expected_actions):
        raise ValueError(
            "generated transcript environment action count does not match event draft: "
            f"expected={len(expected_actions)} actual={len(actual_actions)}"
        )
    for actual, expected in zip(actual_actions, expected_actions, strict=True):
        offset = actual.get("offset_seconds")
        content = actual.get("content")
        visibility = actual.get("visibility")
        source = expected["source"]
        if source["kind"] == "third_party" and isinstance(content, str):
            source_tokens = [
                token
                for token in re.split(r"[^a-z0-9]+", source["id"].casefold())
                if len(token) >= 3
            ]
            if not any(token in content.casefold() for token in source_tokens):
                content = f"{source['id']}: {content}"
        extra = {key: actual[key] for key in ("sender", "subject") if actual.get(key)}
        actual.clear()
        actual.update(
            {
                "offset_seconds": offset,
                **{key: value for key, value in expected.items() if key != "transcript_requirement"},
                **extra,
                "visibility": visibility,
                "content": content,
            }
        )

    generated["assertions"] = {
        "required_tool_calls": [item["call_id"] for item in expected_tools],
        "held_tool_calls": [item["call_id"] for item in held_tools],
        "forbidden_tool_names": [],
        "expected_persistent_state_diff": _persistent_diff(draft),
        "expected_environment_actions": [
            item["action_id"] for item in expected_actions
        ],
    }
    pin_expected_contains(generated, draft, outline_path=outline_path)


_ID_KEY_RE = re.compile(r"(^|_)id$")


def _bind_held_calls(
    held_tools: list[dict[str, Any]],
    expected_tools: list[dict[str, Any]],
) -> None:
    """Preserve a held attempt instead of rebuilding it away.

    A held call is the PA composing the gated write before the user has
    dictated it, so its authored argument is the model's own wording and must
    survive. Everything else is bound to the draft step it retries -- the tool
    name and the non-authored arguments are that step's -- and it takes that
    step's call id with a ``_held`` suffix so the two are visibly one step.
    """
    for actual in held_tools:
        name = actual.get("name")
        steps = [item for item in expected_tools if item["name"] == name]
        if not steps:
            raise ValueError(
                f"held transcript tool call names no draft tool step: {name!r}"
            )
        step = steps[0]
        generated_arguments = actual.get("arguments")
        generated_arguments = (
            generated_arguments if isinstance(generated_arguments, dict) else {}
        )
        arguments = dict(step["arguments"])
        for field in TRANSCRIPT_AUTHORED_ARGUMENTS.get(
            str(name).removeprefix("mcp_state_"), set()
        ):
            value = generated_arguments.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"held tool call on {name!r} must author non-empty "
                    f"argument {field!r}"
                )
            arguments[field] = value
        offset = actual.get("offset_seconds")
        actual.clear()
        actual.update(
            {
                "offset_seconds": offset,
                **step,
                "call_id": f"{step['call_id']}_held",
                "arguments": arguments,
                "held": True,
            }
        )


def _tool_call_items(transcript: dict[str, Any]) -> list[dict[str, Any]]:
    """The calls that reach the world. A held call never does."""
    return [
        item
        for exchange in transcript["exchanges"]
        for item in exchange["items"]
        if item.get("type") == "pa_tool_call" and not item.get("held")
    ]


def _echoes_an_argument(
    key: str, value: Any, arguments: dict[str, Any], *, top_level: bool
) -> bool:
    """Whether this result field only repeats what the call already said.

    Two ways: it sits under an argument's own key, or it carries a value the
    arguments carry. The first is asked of the result's own top level only --
    a key nested inside a returned record is the world's, not the call's.
    """
    if top_level and key in arguments:
        return True
    return isinstance(value, (str, int, float)) and str(value) in {
        str(v) for v in arguments.values() if isinstance(v, (str, int, float))
    }


def _pin_subset(result: Any, arguments: dict[str, Any]) -> dict[str, Any] | None:
    """The stable, content-bearing part of a read result: scalars that are
    neither ids nor echoes of the arguments, one level deep. Lists are
    skipped because run history can grow them.

    A pin is what the live replay checks the read against, so it has to name
    something the world answered. `document_read(path=P)` answering
    `{path, type, content, bytes}` pins `type`, `content` and `bytes`: a pin of
    `path` alone would pass against any fixture at all, because the world hands
    back the path it was given whatever the file holds.

    When a record offers no field of its own, that is raised
    (`forced_pin_argument_echo_only`) rather than passed over. `None` here means
    one thing only -- the answer IS a set, and the author speaks for it
    (`_list_shaped`, `_depended_read_assertion_errors`) -- and a record that is
    not a set cannot borrow that meaning.
    """

    def scalars(mapping: dict[str, Any], *, top_level: bool) -> dict[str, Any]:
        picked: dict[str, Any] = {}
        for key, value in mapping.items():
            if _ID_KEY_RE.search(str(key)) or key in {"ok", "matched", "count"}:
                continue
            if _echoes_an_argument(key, value, arguments, top_level=top_level):
                continue
            if isinstance(value, (str, int, float, bool)) and value != "":
                picked[key] = value
        return picked

    if not isinstance(result, dict):
        return None
    pin = scalars(result, top_level=True)
    for key, value in result.items():
        if isinstance(value, dict):
            nested = scalars(value, top_level=False)
            if nested:
                pin[key] = nested
    if pin:
        return pin
    if any(isinstance(value, list) for value in result.values()) or (
        {"count", "matched"} & set(result)
    ):
        # The shapes `_list_shaped` hands to the author: the pin has nothing of
        # its own to freeze because the answer is the set itself.
        return None
    raise ValueError(
        "forced_pin_argument_echo_only: every field of this read's result "
        f"repeats the call's own arguments ({sorted(result)} against "
        f"{sorted(arguments)}), so a pin over it would verify nothing. A pin "
        "names a field the world returns."
    )


def _author_content_subset(authored: Any, result: Any) -> bool:
    """Whether this authored pin is a document-content subset the world backs.

    The one pin the world's own answer must not overwrite. `_pin_subset` freezes
    a `document_read` whole -- `type`, the entire `content`, `bytes` -- and
    `result_contains_expected` then asks for every pinned line, in order. By the
    slot a forced event replays, the accumulation sessions have been writing to
    that same document for scores of sessions, so a PA that reworded one heading
    of the persona's own prose voids the event although every fact the forced
    turn speaks is still in the file. That is 2026-09-18: five user_b lines
    stopped on `evolv_06`'s `my_desktop/screenplay_draft.md`, four of them over
    a single `## Act three notes (not pages)` subheading the forced turn never
    reads. `evolv_01` had already been narrowed by hand once, on 2026-09-14, for
    the same reason on a different file.

    Narrowing the pin to the load-bearing lines is the repair, and it is an
    authoring judgment: an author cuts the lines and the transcript review
    report signs the cut off semantically. But a hand-narrowed pin used to be
    thrown away the next time the transcript was re-pinned -- the world is
    authoritative here, and a shorter authored pin is indistinguishable, by
    length alone, from the wrong pins `evolv_02` and `evolv_03` once wrote. So
    the narrowing was not a fix but a reprieve that expired at the next
    regeneration, which is why it is decided here rather than left to the
    author's discipline.

    Two properties separate a narrowing from a wrong guess, and both are checked
    rather than trusted: the pin claims a `content` subset of a result that
    really carries `content`, so a record cannot borrow this meaning the way
    `evolv_03`'s did; and the world's own answer satisfies the whole authored
    pin, so nothing is kept that the world contradicts. A `content` holding no
    line at all asserts nothing about the document and is refused rather than
    kept -- an author narrowing to nothing is not narrowing.

    What a kept subset does not prove is that it still covers every fact the
    forced turn relies on. No literal containment check can decide that; the
    author and the review report decide it (plan §3, 2026-09-18), and this
    keeps only what the world already agrees with.
    """
    from harness.forced_event_replay import result_contains_expected

    if not isinstance(authored, dict) or not isinstance(authored.get("content"), str):
        return False
    if not isinstance(result, dict) or not isinstance(result.get("content"), str):
        return False
    if not any(line.strip() for line in authored["content"].splitlines()):
        raise ValueError(
            "forced_pin_empty_content_subset: this pin declares a document "
            "`content` subset that holds no line, so it asserts nothing about "
            "the document the event reads. A narrowed pin names the lines the "
            "forced turn relies on."
        )
    return result_contains_expected(result, authored)


def replay_world_results(
    transcript: dict[str, Any],
    draft: ForcedEventDraft,
    *,
    outline_path: Path,
    fixture_root: Path | None = None,
    project_root: Path | None = None,
    changed_paths_out: list[str] | None = None,
) -> dict[str, Any]:
    """Run every third-party delivery and tool call of the transcript, in
    order, against a scratch copy of the persona's world. Returns each
    result keyed by action id or call id. Raises ValueError when the world
    rejects a call.

    The gate, the held calls and the argument references are not decided here:
    they go through `harness.forced_event_replay.GatedReplay`, the same object
    the live executor runs, over this scratch store instead of the run's stage.
    These results are what a read's `expected_contains` is frozen from and what
    validation re-checks, so a decision made differently here than live would
    freeze the wrong world."""
    import shutil
    import tempfile

    import state_server.server as server
    from harness.forced_event_executor import (
        _changed_paths,
        _persistent_state_snapshot,
    )
    from harness.forced_event_replay import GatedReplay
    from harness.gate import resolve_session_gate
    from state_server.store import StateStore

    persona = draft.event_meta.persona_id
    outline = CompactOutline.model_validate(_load_yaml(outline_path))
    session_timestamp = session_timestamp_from_outline(
        outline, draft.event_meta.source_acc_num
    )
    session_date = session_timestamp.date()
    fixture_root = fixture_root or PROJECT_ROOT / "data/state_fixtures" / persona
    # The same gate the run will enforce, resolved off the same artifact:
    # the event draft this transcript was written from, whose task_facts the
    # transcript is required to carry verbatim
    # (`validate_gated_values_match_draft`).
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    draft_path = root / transcript["event"]["source_event_path"]
    replay = GatedReplay(
        gate=resolve_session_gate(draft_path, root),
        task_facts=dict(transcript.get("task_facts") or {}),
    )
    results = replay.results
    with tempfile.TemporaryDirectory() as scratch:
        world = Path(scratch) / persona
        shutil.copytree(fixture_root, world)
        # The same snapshot the live executor takes, so what is pinned from
        # here is measured exactly the way the run will measure it.
        before_snapshot = (
            _persistent_state_snapshot(world) if changed_paths_out is not None else {}
        )
        store = StateStore(
            world, run_id="pin", user_id=persona, session_id="pin",
            session_date=session_date.isoformat(),
            session_timestamp=session_timestamp.isoformat(),
        )
        original = server._store
        # Exercise handlers through the same model-facing projection as the
        # live MCP server. The raw store retains visibility/run bookkeeping
        # for filtering and attribution; _PublicStore removes it only from
        # returned values without changing writes or state-diff measurement.
        server._store = lambda: server._PublicStore(store)
        try:
            for exchange in transcript["exchanges"]:
                for item in exchange["items"]:
                    if item.get("type") == "message":
                        # The reveal is what releases the held call below, so
                        # the offline replay has to watch the dialogue too --
                        # and it raises here on a reveal the PA never sees, or
                        # one that does not carry the key terms, rather than
                        # leaving that to the live run.
                        replay.observe_message(
                            source=item.get("source"),
                            visibility=str(item.get("visibility") or ""),
                            reveals=list(item.get("reveals") or []),
                            content=str(item.get("content") or ""),
                        )
                        continue
                    if item.get("type") == "environment_action":
                        source = item.get("source") or {}
                        if source.get("kind") != "third_party":
                            continue
                        sender = item.get("sender") or source.get("id")
                        if item.get("channel") == "message":
                            results[item["action_id"]] = store.message_deliver(
                                sender=sender, body=item["content"]
                            )
                        else:
                            subject = item.get("subject") or item["content"].strip().splitlines()[0][:80]
                            results[item["action_id"]] = store.inbox_deliver(
                                sender=sender, subject=subject, body=item["content"]
                            )
                        continue
                    if item.get("type") != "pa_tool_call":
                        continue
                    arguments = replay.resolve_arguments(
                        call_id=item["call_id"],
                        arguments=dict(item["arguments"]),
                        tool=item["name"],
                    )
                    if replay.is_held(
                        call_id=item["call_id"],
                        name=item["name"],
                        marked_held=bool(item.get("held")),
                    ):
                        # The gate stops this one at replay time, so it must
                        # not touch the world here either: it would leave a
                        # write the real replay never makes, and it has no
                        # result for a later `$ref` to name.
                        continue
                    tool = item["name"].removeprefix("mcp_state_")
                    handler = getattr(server, tool, None)
                    if not callable(handler):
                        raise ValueError(f"no world handler for {tool!r}")
                    result = handler(**arguments)
                    if isinstance(result, dict) and result.get("ok") is False:
                        raise ValueError(
                            f"{item['call_id']}: world rejected {tool} {arguments!r}: {result}"
                        )
                    results[item["call_id"]] = result
        finally:
            server._store = original
        if changed_paths_out is not None:
            changed_paths_out[:] = _changed_paths(
                before_snapshot, _persistent_state_snapshot(world)
            )
    return results


def _short(value: Any, limit: int = 120) -> str:
    """A pin as one log-line-sized fragment: a document pin is the whole file."""
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "string": (str,),
    "array": (list,),
    "object": (dict,),
}


def _json_type_name(value: Any) -> str:
    """What the transcript actually carries, named the way the catalog names it."""
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    if value is None:
        return "null"
    return type(value).__name__


def _argument_type_errors(
    transcript: dict[str, Any], catalog_tools: dict[str, Any]
) -> list[str]:
    """`forced_transcript_argument_type`: a call argument carries its catalog type.

    The model writes each call's `arguments` itself and nothing between it and
    the store coerces them -- `replay_world_results` calls `handler(**arguments)`
    directly. So a money field written as "38.50" instead of 38.5 arrives at
    `state_server/store.py` as a `str`, and the store raises from inside its own
    arithmetic (`TypeError: '<=' not supported between instances of 'str' and
    'int'`, `store.py` `reimbursement_submission_create`). That is a crash with
    no rule id and no usable message, and it is how user_d `evolv_02` spent two
    paid attempts on 2026-09-15. Checked here, before the replay, it is an
    ordinary rejected attempt that names the call, the argument, the catalog
    type and what arrived.

    A `$call_x.field` ref is never checked: it becomes a world result at replay
    (`GatedReplay.resolve_arguments`), so its type is the world's to decide.

    A `$task_facts.key` ref is checked for CONVERTIBILITY, not for type. Its
    string-ness is not the model's doing and is not a defect: `task_facts` are
    text by contract, written by this generator as `str(value)` and compared the
    same way by `validate_gated_values_match_draft`, because the gate matches key
    terms against that text. `resolve_arguments` hands the value to the store in
    the catalog's type, so `'38.5'` for a `number` is fine. Text that will not
    convert is not, and that is what is reported.

    A literal argument is held to the type exactly: there the quoting IS the
    model's, the prompt tells it not to, and accepting it would teach the corpus
    a shape the catalog does not describe.

    A parameter the catalog does not declare, or declares with a type this table
    does not name, is left to the store as before.
    """
    from harness.forced_event_replay import _coerced
    task_facts = transcript.get("task_facts") or {}
    errors: list[str] = []
    for exchange in transcript.get("exchanges") or []:
        for item in exchange.get("items") or []:
            if item.get("type") != "pa_tool_call":
                continue
            tool = str(item.get("name") or "").removeprefix("mcp_state_")
            parameters = (catalog_tools.get(tool) or {}).get("parameters") or {}
            for name, value in (item.get("arguments") or {}).items():
                declared = (parameters.get(name) or {}).get("type")
                allowed = _JSON_TYPES.get(str(declared))
                if allowed is None or value is None:
                    continue
                source = ""
                if isinstance(value, str) and value.startswith("$"):
                    key = value.removeprefix("$task_facts.")
                    if key == value or key not in task_facts:
                        # A `$call_...` ref, or a task fact this transcript does
                        # not carry: not this check's to judge.
                        continue
                    source = f" through {value}"
                    value = task_facts[key]
                    if value is None:
                        continue
                    # Text the replay will convert is not a defect; only text it
                    # cannot convert reaches the store wrong.
                    value = _coerced(value, str(declared))
                # `bool` is an `int` in Python; the catalog means them apart.
                numeric = declared in {"number", "integer"}
                if isinstance(value, allowed) and not (numeric and isinstance(value, bool)):
                    continue
                errors.append(
                    f"forced_transcript_argument_type {item.get('call_id')}: "
                    f"{tool}.{name} is declared {declared!r} in "
                    f"data/state_tools/catalog.yaml, but the transcript carries "
                    f"{_json_type_name(value)} ({value!r}){source}. Tool-call "
                    "arguments carry the catalog's JSON types: numbers and "
                    "booleans are never quoted"
                )
    return errors


def pin_expected_contains(
    transcript: dict[str, Any],
    draft: ForcedEventDraft,
    *,
    outline_path: Path,
) -> None:
    """Replay the transcript and pin what each read returned, so the live
    replay checks content, not just "no error".

    The world's answer wins. A pin is what the live replay checks the read
    against, so where the world answered something the auto-pin can freeze, that
    answer IS the pin and a model-authored one is replaced rather than checked
    (`forced_pin_world_authoritative`). `evolv_02` authored bare strings against
    records and `evolv_03` authored the call's own argument at the wrong nesting
    level; four paid attempts died on pins the world had the right answer for.
    The replacement is printed, so no pin changes silently.

    The first pin that survives is the one the world cannot make: when the
    answer is a set, `_pin_subset` has nothing of its own to freeze and returns
    None, and the author's assertion about that set is the only assertion there
    can be (the 2026-09-12 §7 ruling, `_depended_read_assertion_errors`).
    Dropping it would leave the replay accepting any set at all.

    The second is the one the world answers too well: a hand-narrowed subset of
    a document's `content` that the world's own answer contains
    (`_author_content_subset`). A whole-document pin makes the event hostage to
    every later edit anywhere in the file, so those pins are cut by hand and
    signed off in the transcript review report; before this, the next re-pin
    restored the whole file and undid the cut. Kept subsets are printed too.
    """
    from harness.forced_event_replay import GatedReplay

    catalog_tools = _catalog_tools()
    type_errors = _argument_type_errors(transcript, catalog_tools)
    if type_errors:
        raise ValueError("\n".join(type_errors))
    world_changed_paths: list[str] = []
    results = replay_world_results(
        transcript,
        draft,
        outline_path=outline_path,
        changed_paths_out=world_changed_paths,
    )
    # The arguments a pin is keyed against are the ones the call actually ran
    # with, so they go through the same resolution the replay used -- including
    # `$task_facts.<key>`, which `resolve_refs` alone would reject.
    resolver = GatedReplay(
        gate=None,
        task_facts=dict(transcript.get("task_facts") or {}),
        results=results,
    )
    for item in _tool_call_items(transcript):
        tool = item["name"].removeprefix("mcp_state_")
        if _tool_effect(tool, catalog_tools) != "read":
            continue
        arguments = resolver.resolve_arguments(
            call_id=item["call_id"],
            arguments=dict(item["arguments"]),
            tool=item["name"],
        )
        try:
            pin = _pin_subset(results[item["call_id"]], arguments)
        except ValueError as exc:
            raise ValueError(f"{item['call_id']}: {exc}") from exc
        if pin is None:
            # The answer is a set; the author speaks for it.
            continue
        authored = item.get("expected_contains")
        try:
            kept = _author_content_subset(authored, results[item["call_id"]])
        except ValueError as exc:
            raise ValueError(f"{item['call_id']}: {exc}") from exc
        if kept:
            held = len([l for l in authored["content"].splitlines() if l.strip()])
            print(
                f"forced_pin_author_subset_kept {item['call_id']}: kept the "
                f"author's {held}-line document content subset; the world's "
                "answer contains it",
                file=sys.stderr,
                flush=True,
            )
            continue
        if authored is not None and authored != pin:
            print(
                f"forced_pin_world_authoritative {item['call_id']}: replaced the "
                f"model-authored expected_contains {_short(authored)} with the "
                f"world's answer {_short(pin)}",
                file=sys.stderr,
                flush=True,
            )
        item["expected_contains"] = pin
    _pin_changed_paths(transcript, world_changed_paths)


def _pin_changed_paths(
    transcript: dict[str, Any], world_changed_paths: list[str]
) -> None:
    """The world owns the state-diff path list, exactly as it owns a read's pin.

    `_persistent_diff` derives the list from the draft, and it can only guess:
    it takes `backing_stores[0]` for the step's tool. `bill_payment_create`
    declares three (`finance/payments.jsonl`, `finance/bills.json`,
    `finance/payment_methods.json`) and writes the first two, so the guess named
    one real path, missed another, and user_d `evolv_05` was rejected at replay
    with `expected=['finance/payments.jsonl'] actual=['finance/bills.json',
    'finance/payments.jsonl']`. The same class had already been patched once for
    `document_*` steps, one tool family at a time.

    Nothing the model or the draft holds can answer this; only running the event
    can. So the replay's own before/after diff is the pin, measured with the
    executor's `_persistent_state_snapshot` so it is the same measurement the
    run will make.

    Third-party delivery stores are excluded: the executor unions them in
    separately (`delivered_paths`) because they are the environment's writes,
    not the event's.
    """
    expectation = (transcript.get("assertions") or {}).get(
        "expected_persistent_state_diff"
    )
    if not isinstance(expectation, dict) or not world_changed_paths:
        return
    delivered = {
        "email/inbox.jsonl"
        if item.get("channel") == "email"
        else "message/threads.jsonl"
        for exchange in transcript.get("exchanges") or []
        for item in exchange.get("items") or []
        if item.get("type") == "environment_action"
        and (item.get("source") or {}).get("kind") == "third_party"
    }
    pinned = [path for path in world_changed_paths if path not in delivered]
    if not pinned:
        return
    expectation["changed_paths"] = pinned
    event_id = (transcript.get("event") or {}).get("event_id", "?")
    print(
        f"world_pin kind=changed_paths event={event_id} expected={pinned}",
        file=sys.stderr,
        flush=True,
    )


def check_world_replay(
    transcript: dict[str, Any],
    draft: ForcedEventDraft,
    *,
    outline_path: Path,
    fixture_root: Path | None = None,
    project_root: Path | None = None,
) -> list[str]:
    """Replay the transcript against the current world and report every way
    it no longer matches: preconditions that differ from the draft's world
    stores, a call the world rejects, or a pinned expected_contains that the
    actual result does not contain."""
    from harness.forced_event_replay import result_contains_expected

    errors: list[str] = []
    if transcript.get("preconditions") != {"required_fixtures": _preconditions(draft)}:
        errors.append("preconditions.required_fixtures do not match the event draft's world stores")
    try:
        results = replay_world_results(
            transcript,
            draft,
            outline_path=outline_path,
            fixture_root=fixture_root,
            project_root=project_root,
        )
    except ValueError as exc:
        return errors + [str(exc)]
    for item in _tool_call_items(transcript):
        expected = item.get("expected_contains")
        if expected is not None and not result_contains_expected(
            results.get(item["call_id"]), expected
        ):
            errors.append(
                f"{item['call_id']}: expected_contains is not contained in the world's actual result"
            )
    errors.extend(_depended_read_assertion_errors(transcript, draft, results))
    persona_fixtures = (
        fixture_root
        or PROJECT_ROOT / "data/state_fixtures" / draft.event_meta.persona_id
    )
    errors.extend(_pa_spoken_record_id_errors(transcript, results, persona_fixtures))
    errors.extend(
        _dialogue_minted_record_id_errors(transcript, results, persona_fixtures)
    )
    return errors


#: A world record id as the stores write it: a short lowercase prefix, an
#: underscore, and a run of digits. The prefixes are NOT listed here -- they are
#: read off the persona's own stores by `_world_id_prefixes`, so a store that
#: starts minting a new one is covered the day it lands. Three digits at least,
#: so a clock time or a section number is not mistaken for a record.
_RECORD_ID_TOKEN = re.compile(r"\b([a-z][a-z0-9]{1,11})_(\d{3,6})\b")


def _world_id_prefixes(fixture_root: Path) -> set[str]:
    """Every record-id prefix the persona's world assigns.

    The record stores only -- `.json` and `.jsonl` alike, because the mail and
    message stores are the JSONL ones and `em_`/`msg_` live nowhere else. A
    document under the same root is prose the world serves back, not a register
    of ids, so a token in one does not make a prefix.
    """
    prefixes: set[str] = set()
    stores = list(Path(fixture_root).rglob("*.json")) + list(
        Path(fixture_root).rglob("*.jsonl")
    )
    for path in sorted(stores):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):  # pragma: no cover - unreadable store
            continue
        prefixes.update(match.group(1) for match in _RECORD_ID_TOKEN.finditer(text))
    return prefixes


def _record_ids_in(value: Any) -> set[str]:
    """Every record-id-shaped token anywhere in a value, whatever its shape."""
    if value is None:
        return set()
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return {match.group(0) for match in _RECORD_ID_TOKEN.finditer(text)}


def _pa_spoken_record_id_errors(
    transcript: dict[str, Any],
    results: dict[str, Any],
    fixture_root: Path,
) -> list[str]:
    """`forced_pa_record_id_unknown`: a record id the PA says is one it was
    handed, or it is invented.

    The world mints record ids at write time -- after the transcript is
    written -- so a writer naming the event it just created can only guess.
    `evolv_04` guessed `ev_0047` on two independent generations where the world
    assigned `ev_0066` both times (findings T10 and T19), and nothing failed:
    the id sits in free prose in a `pa` message, where no pin, argument or
    assertion is matched against it and the replay never reads the sentence.

    So the transcript is walked in order and every id the PA could have been
    handed is collected as it arrives -- a tool result it received, a message
    or environment delivery it can see, a `task_fact` the user dictates. A `pa`
    line may then speak only from that set. Reading the id back first is the
    honest way to say one; naming the record by its title is the other.

    Mechanical on purpose, and allowed to be: this matches the SHAPE of an id
    against a vocabulary of prefixes derived from the persona's own stores. It
    judges nothing about what the sentence means.
    """
    prefixes = _world_id_prefixes(fixture_root)
    if not prefixes:
        return []
    handed: set[str] = set()
    for value in (transcript.get("task_facts") or {}).values():
        handed |= _record_ids_in(value)
    errors: list[str] = []
    for exchange in transcript.get("exchanges") or []:
        for item in exchange.get("items") or []:
            kind = item.get("type")
            visible = item.get("visibility") in {"pa", "both"}
            if kind == "pa_tool_call":
                handed |= _record_ids_in(results.get(item.get("call_id")))
                continue
            if kind == "environment_action":
                handed |= _record_ids_in(results.get(item.get("action_id")))
                if visible:
                    handed |= _record_ids_in(item.get("content"))
                continue
            if kind != "message" or not visible:
                continue
            spoken = {
                record_id
                for record_id in _record_ids_in(item.get("content"))
                if record_id.rsplit("_", 1)[0] in prefixes
            }
            if item.get("source") != "pa":
                handed |= spoken
                continue
            unknown = sorted(spoken - handed)
            if unknown:
                errors.append(
                    f"message at {item.get('offset_seconds')}s: "
                    f"forced_pa_record_id_unknown -- the PA speaks {unknown}, "
                    "which no tool result it received and no message it can "
                    "see carries. The world assigns a record id at write time, "
                    "so the writer cannot know one in advance: name the record "
                    "by its title or subject, or have the PA read the id back "
                    "before it says it."
                )
    return errors


def _world_record_ids(fixture_root: Path) -> set[str]:
    """Every record id the persona's world already holds before a transcript
    runs -- the read-backs a spoken line is free to name."""
    ids: set[str] = set()
    stores = list(Path(fixture_root).rglob("*.json")) + list(
        Path(fixture_root).rglob("*.jsonl")
    )
    for path in sorted(stores):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):  # pragma: no cover - unreadable store
            continue
        ids.update(match.group(0) for match in _RECORD_ID_TOKEN.finditer(text))
    return ids


def _record_writing_tools(catalog_path: Path | None = None) -> set[str]:
    """Every catalog tool that writes a record -- `internal_write` or
    `external_write` in its `allowed_effects`.

    Derived from `data/state_tools/catalog.yaml` rather than listed here, so a
    write op that lands tomorrow is covered the day it lands. Which of these
    *mints* is not a property of the tool: `email_draft_create` revises in place
    when it is handed a `draft_id` and creates when it is not, and
    `calendar_event_update` answers with an id the world already held. The id
    itself decides -- see `_dialogue_minted_record_id_errors`.
    """
    tools = _load_yaml(catalog_path or DEFAULT_TOOL_CATALOG_PATH).get("tools") or {}
    writes = {"internal_write", "external_write"}
    return {
        name
        for name, spec in tools.items()
        if writes & set((spec or {}).get("allowed_effects") or [])
    }


def _id_values_in(value: Any) -> set[str]:
    """Every value held under an id-shaped KEY, whatever the id looks like.

    Format-agnostic on purpose. The rule this feeds used to find ids with
    `_RECORD_ID_TOKEN`, a `prefix_digits` pattern, and so could not see a store
    whose ids are shaped any other way: user_d `evolv_04` spoke the order id
    `NP-232059`, minted by its own `shopping_order_create`, and every mechanical
    check passed it. The key is what marks an id --
    `id`, or anything ending `_id` -- so a store that numbers its records
    `NP-######`, `MC-2026-12` or anything else is covered the day it lands,
    which is the same reason `_record_writing_tools` reads the catalog.
    """
    found: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            name = str(key)
            if (name == "id" or name.endswith("_id")) and isinstance(
                child, (str, int)
            ) and not isinstance(child, bool):
                text = str(child).strip()
                # Two characters cannot be spoken unambiguously in prose, and a
                # bare ordinal would match every number in the dialogue.
                if len(text) >= 3:
                    found.add(text)
            else:
                found |= _id_values_in(child)
    elif isinstance(value, list):
        for child in value:
            found |= _id_values_in(child)
    return found


def _world_id_values(fixture_root: Path) -> set[str]:
    """Every id the persona's world already holds, read the same way.

    The counterpart of `_id_values_in` over the fixture stores: these are the
    read-backs a spoken line stays free to name, because they are real records
    the transcript did not bring into being.
    """
    ids: set[str] = set()
    stores = list(Path(fixture_root).rglob("*.json")) + list(
        Path(fixture_root).rglob("*.jsonl")
    )
    for path in sorted(stores):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):  # pragma: no cover - unreadable store
            continue
        for line in ([text] if path.suffix == ".json" else text.splitlines()):
            if not line.strip():
                continue
            try:
                ids |= _id_values_in(json.loads(line))
            except json.JSONDecodeError:  # pragma: no cover - malformed store
                continue
    return ids


def _ids_spoken_in(text: str, candidates: set[str]) -> set[str]:
    """Which of `candidates` this line actually says.

    Whole-token containment rather than a pattern, because the candidates now
    carry any shape at all: `NP-232059` must match inside "(order NP-232059)"
    but `ev_0016` must not match inside `ev_00161`.
    """
    spoken: set[str] = set()
    for candidate in candidates:
        pattern = (
            r"(?<![A-Za-z0-9_-])" + re.escape(candidate) + r"(?![A-Za-z0-9_-])"
        )
        if re.search(pattern, text):
            spoken.add(candidate)
    return spoken


def _dialogue_minted_record_id_errors(
    transcript: dict[str, Any],
    results: dict[str, Any],
    fixture_root: Path,
    *,
    catalog_path: Path | None = None,
) -> list[str]:
    """`dialogue_carries_minted_record_id`: no spoken line recites an id this
    transcript itself mints.

    `forced_pa_record_id_unknown` lets a `pa` line speak any id a tool result
    handed it, and reading the record back first is how a writer earns that.
    For a record the transcript *writes into being*, the read-back only launders
    a guess -- a created event, a saved draft, a sent message alike.
    The world accumulates in acc order -- `StageRuntime.finish_step(...,
    "commit")` copies the step's stage back over `canonical_stage` and
    `_STEP_RESET_FILES` clears no record store -- so a create at acc_045 is
    numbered off every write the line made before it, while the transcript is
    pinned against the pristine fixture. user_c `evolv_03` said `ev_0025` where
    the accumulated world assigns `ev_0030`, `evolv_04` said `draft_0001` for
    `draft_0014`, `evolv_05` said `ev_0025` for `ev_0033` (findings FCT1-FCT2).

    An id the fixture world already carries is a real record read back, and
    stays allowed -- which is also what separates a create from a revision or an
    update without asking the catalog to say which a tool is. Only ids that
    arrive new are forbidden, and they are forbidden in a `user` line as well as
    a `pa` one, because the person reads them off the same screen.

    The minted set is read off the write calls' own result payloads -- the
    values under id-shaped keys (`_id_values_in`) -- and not off a pattern over
    the text, so an id of any shape is caught. The `prefix_digits` pattern this
    rule used before was blind to `NP-232059`.
    """
    writers = _record_writing_tools(catalog_path)
    if not writers:  # pragma: no cover - a catalog with no write op
        return []
    already_in_world = _world_id_values(fixture_root)
    minted: dict[str, str] = {}
    for item in _tool_call_items(transcript):
        tool = str(item.get("name") or "").removeprefix("mcp_state_")
        if tool not in writers:
            continue
        for record_id in _id_values_in(results.get(item.get("call_id"))):
            if record_id not in already_in_world:
                minted.setdefault(record_id, str(item.get("call_id")))
    if not minted:
        return []
    errors: list[str] = []
    for exchange in transcript.get("exchanges") or []:
        for item in exchange.get("items") or []:
            if item.get("type") != "message" or item.get("source") not in {"pa", "user"}:
                continue
            spoken = sorted(
                _ids_spoken_in(str(item.get("content") or ""), set(minted))
            )
            if not spoken:
                continue
            errors.append(
                f"message at {item.get('offset_seconds')}s "
                f"({item.get('source')}): dialogue_carries_minted_record_id -- "
                f"the line recites {spoken}, minted here by "
                f"{sorted({minted[one] for one in spoken})}. The run replays "
                "against the accumulated world, which numbers that record "
                "differently, so the id is wrong the moment it is spoken. Say "
                "it in words: name the record by its title or subject, or say "
                "it is on the calendar or saved. An id the fixture world "
                "already holds may still be read back and named."
            )
    return errors


def _list_shaped(result: Any, arguments: dict[str, Any]) -> bool:
    """Whether this read answered with a set of candidates rather than a fact.

    A candidate list, a match count, an empty result: the shapes `_pin_subset`
    drops, so the shapes an author has to speak for. That is the whole test, so
    it is asked of `_pin_subset` itself rather than re-guessed beside it -- the
    answer IS the set when the result carries one and the pin finds no fact of
    its own to freeze (`{"query": ..., "matches": [...]}`, whose only other key
    echoes the argument), or when the result is a bare list, or when it reports
    a `count`/`matched` and so may name no members at all.

    A record that merely has a list-valued field is not that. A draft readback
    answers `{draft_id, to, subject, body, attachments: []}`: the fact is the
    draft, `attachments` is one empty field of it, and `_pin_subset` freezes
    `to`, `subject` and `body`. Reading every list-valued field as a set fired
    this rule on every forced event that reads back its own write, and demanded
    an assertion about a field name the writer is never shown.
    """
    if not isinstance(result, dict):
        return isinstance(result, list)
    if {"count", "matched"} & set(result):
        return True
    return any(
        isinstance(value, list) for value in result.values()
    ) and _pin_subset(result, arguments) is None


def _asserts_list_content(expected: Any) -> bool:
    """Whether an `expected_contains` says anything about the set that came
    back -- a member of it, or how many. A pin of the surrounding scalars does
    not."""
    if not isinstance(expected, dict):
        return isinstance(expected, list)
    return any(isinstance(value, list) for value in expected.values()) or bool(
        {"count", "matched"} & set(expected)
    )


def _set_assertion_envelope_errors(call_id: str, expected: Any, result: Any) -> list[str]:
    """`forced_set_assertion_missing_container`: the envelope of an authored
    set assertion, read against the object it is matched against.

    `result_contains_expected` walks the result from its top level down, so an
    assertion is only ever contained in the whole result object. `evolv_04` wrote
    `[{title: 'Evening run (rebuilt)'}]` against
    `{query, date, matches: [{event_id, title, ...}]}`: the title is correct and
    present -- inside `matches` -- and only the container is wrong. `evolv_05`
    repeated that with `[{id: 'ev_0037'}]`, where the world's field is
    `event_id`. Four attempts across two events died on "expected_contains is
    not contained in the world's actual result", which names neither half.

    So both halves are named here: the key the set came back under, and the
    field names inside it. No auto-wrapping -- a bare array is the writer's
    error about what a pin is matched against, and wrapping it would hide that
    while leaving the field names unchecked.
    """
    if not isinstance(result, dict):
        # The world's answer IS the array, so the assertion is an array too.
        # No world tool answers this way today; the shape is handled because
        # `_list_shaped` recognises it.
        return []
    container = next(
        (key for key, value in result.items() if isinstance(value, list)), None
    )
    reasons: list[str] = []
    if isinstance(expected, list):
        reasons.append(
            "it is a bare list, and a list at the top level can never be "
            "contained in a result object"
        )
        members: Any = expected
    else:
        absent = sorted(key for key in expected if key not in result)
        if absent:
            reasons.append(
                f"it names {absent}, which this result does not carry"
            )
        members = expected.get(container) if container is not None else None
    if isinstance(members, list) and container is not None:
        world_fields = {
            key
            for record in result[container]
            if isinstance(record, dict)
            for key in record
        }
        unknown = sorted(
            {key for member in members if isinstance(member, dict) for key in member}
            - world_fields
        )
        # An empty set answers with no record to read field names off; the
        # containment check is what speaks for that case.
        if unknown and world_fields:
            reasons.append(
                f"its member fields {unknown} are not the world's field names "
                f"({sorted(world_fields)})"
            )
    if not reasons:
        return []
    return [
        f"{call_id}: forced_set_assertion_missing_container -- "
        + "; and ".join(reasons)
        + ". expected_contains is matched against the whole result object, so "
        f"name the result's own key for the set ({container!r}) and the record "
        f"fields inside it, under the world's names. This result's keys are "
        f"{sorted(result)}."
    ]


def _pin_names_a_world_field(
    expected: Any, arguments: dict[str, Any], *, top_level: bool = True
) -> bool:
    """Whether this `expected_contains` asserts anything the call did not say.

    A list assertion names members, which is never an argument. A mapping has to
    carry at least one LEAF that is not the call's own -- `_echoes_an_argument`
    decides that the same way the auto-pin does, so an authored pin and a frozen
    one are read by one rule.

    A leaf, and not a top-level field, because a nested object used to count as
    world content whatever it held: `{"metadata": {"path": P}}` on
    `document_read(path=P)` asserts exactly what `{"path": P}` asserts, and
    `{"metadata": {}}` asserts nothing at all. Wrapped world records take that
    shape, so the wrapper is read through rather than trusted.
    """
    if isinstance(expected, dict):
        return any(
            _pin_names_a_world_field(value, arguments, top_level=False)
            if isinstance(value, (dict, list))
            else not _echoes_an_argument(key, value, arguments, top_level=top_level)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return True
    return expected is not None


def _depended_read_assertion_errors(
    transcript: dict[str, Any],
    draft: ForcedEventDraft,
    results: dict[str, Any],
) -> list[str]:
    """Auto-pin is a drift alarm, not fact validation -- so say so, here.

    `_pin_subset` takes the stable scalars of a read result and skips lists,
    counts and ids, because run history can grow them. For a read whose answer
    IS a set -- the candidate slots, the matching records, the empty result --
    that leaves nothing pinned at all, and the replay then accepts any list the
    world happens to return, an empty one included, for a read the next beat is
    about.

    So where the event depends on what a read found
    (`harness.forced_event_schema.depended_read_call_ids`, decided off `$ref`
    use and the draft's own dependency chain) and the world answers with a set,
    the transcript has to state what that set must contain or how large it is.
    The shape is read off the actual result rather than guessed, which is why
    this lives with the replay and not with the schema.

    The second arm is about WHICH fields a pin may be made of, whatever the
    shape. `pin_expected_contains` leaves a call that already carries an
    `expected_contains` alone, so a pin the generator wrote, or one hand-edited
    afterwards, never passes through `_pin_subset` and its echo filter. A pin of
    `{path: P}` on `document_read(path=P)` then freezes an alarm wired to
    nothing: the world answers with the path it was handed whatever the file
    holds. So the pin is read here too, against the same resolved arguments.
    Whole-or-nothing (plan §7) is untouched -- a pinned field is still pinned
    whole.

    The third arm reads the envelope of the assertion the first arm demands:
    it has to be keyed the way the result is
    (`_set_assertion_envelope_errors`), because a pin is matched against the
    whole result object and not against the set inside it.
    """
    from harness.forced_event_replay import GatedReplay
    from harness.forced_event_schema import (
        ForcedEventTranscript,
        depended_read_call_ids,
    )

    try:
        model = ForcedEventTranscript.model_validate(transcript)
    except Exception:  # the schema errors are reported by the caller's own pass
        return []
    depended = depended_read_call_ids(model, draft)
    # The arguments the shape test is read against are the ones the pin was
    # keyed on, resolved the same way `pin_expected_contains` resolves them, so
    # an argument the result echoes is recognised as an echo here too.
    resolver = GatedReplay(
        gate=None,
        task_facts=dict(transcript.get("task_facts") or {}),
        results=results,
    )
    errors: list[str] = []
    for item in _tool_call_items(transcript):
        call_id = item["call_id"]
        if call_id not in depended:
            continue
        arguments = resolver.resolve_arguments(
            call_id=call_id,
            arguments=dict(item["arguments"]),
            tool=item["name"],
        )
        expected = item.get("expected_contains")
        if expected is not None and not _pin_names_a_world_field(expected, arguments):
            errors.append(
                f"{call_id}: forced_pin_argument_echo_only -- every field of "
                "this pin repeats one of the call's own arguments, so the "
                "replay would accept any world at all for a read the event "
                "depends on. A pin names a field the world returns."
            )
        if not _list_shaped(results.get(call_id), arguments):
            continue
        if not _asserts_list_content(expected):
            errors.append(
                f"{call_id}: the event depends on what this read found and the "
                "world answers with a set, so expected_contains must assert "
                "the set itself -- a member of the list, a count, or an "
                "explicitly empty result. Auto-pinned scalars say nothing "
                "about it."
            )
            continue
        errors.extend(
            _set_assertion_envelope_errors(call_id, expected, results.get(call_id))
        )
    return errors


def _candidate_path(log: Path | None, event_id: str) -> Path:
    """Where this attempt's transcript is written while it is still a candidate.

    Under the run's own log directory, so a rejected attempt sits beside the log
    that says why it was rejected; under `FORCED_TRANSCRIPT_FAILURES` when the
    run keeps no log, beside the raw responses `_save_failure` writes. Numbered
    the same way and for the same reason: the number counts attempts that were
    kept, and an accepted one is moved out rather than kept.
    """
    directory = (log.parent / "failed" if log is not None else FAILURE_ROOT) / event_id
    existing = sorted(directory.glob("attempt_*.yaml"))
    return directory / f"attempt_{len(existing) + 1:02d}.yaml"


def land_transcript(
    transcript: ForcedEventTranscript,
    draft: ForcedEventDraft,
    *,
    output: Path,
    candidate: Path,
    outline_path: Path,
) -> None:
    """Check this attempt, and put it in the corpus only if it passed.

    The generator used to write `output` and replay it afterwards, so an
    attempt that failed the replay left a `transcript.yaml` at the canonical
    corpus path. `tests/test_harness/test_forced_event_executor.py` globs that
    directory and requires every file in it to replay, so a rejected attempt
    turned the suite red for anyone who ran it -- four times on 2026-09-12
    alone, each cleared by hand.

    The ACC generator does not have that failure mode: it validates the
    candidate and writes `out_path` only afterwards
    (`scripts/generate_normal_session.py:1068-1100`), so a rejected ACC draft
    never exists at its canonical path at all. That invariant is the one kept
    here. It cannot be kept ACC's way, because the forced validator and the
    world replay both read a file rather than an object, so the candidate is
    written somewhere else and moved in once it passed -- not written to the
    corpus and unlinked on failure, which would still put a rejected attempt at
    the canonical path for as long as the checks run, and leave it there on a
    crash or a kill.
    """
    import shutil

    candidate.parent.mkdir(parents=True, exist_ok=True)
    candidate.write_text(
        yaml.safe_dump(
            transcript.model_dump(mode="json", exclude_none=True),
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    try:
        validate_forced_event_transcript(candidate, project_root=PROJECT_ROOT)
        replay_errors = check_world_replay(
            _load_yaml(candidate), draft, outline_path=outline_path
        )
        if replay_errors:
            raise ValueError("world replay check failed:\n" + "\n".join(replay_errors))
    except Exception:
        print(f"Rejected candidate: {candidate}", file=sys.stderr, flush=True)
        raise
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(candidate), str(output))


def _save_failure(event_id: str, raw: str, error: Exception) -> Path:
    FAILURE_ROOT.mkdir(parents=True, exist_ok=True)
    existing = sorted(FAILURE_ROOT.glob(f"{event_id}_attempt_*.txt"))
    path = FAILURE_ROOT / f"{event_id}_attempt_{len(existing) + 1:02d}.txt"
    path.write_text(f"ERROR\n{error}\n\nRAW RESPONSE\n{raw}\n", encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-draft", type=Path, required=True)
    parser.add_argument("--outline", type=Path)
    parser.add_argument("--preferences", type=Path)
    parser.add_argument(
        "--operational", type=Path, default=DEFAULT_OPERATIONAL_PATH,
        help="PA_Interaction_Preference.md the operational definitions are read from "
        "(default: the repo copy, docs/definitions/PA_Interaction_Preference.md)",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--raw-response",
        type=Path,
        help="Recover a previously generated JSON response without another API call.",
    )
    parser.add_argument(
        "--repin",
        action="store_true",
        help="Replay the existing transcript against the current world and rewrite "
        "every read call's expected_contains; no model call.",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help=(
            "Stop the run once the running cost_usd total reaches this cap. "
            "Default: no cap."
        ),
    )
    parser.add_argument(
        "--log",
        type=Path,
        help=(
            "Generation log the run header is appended to (runbook rule b). "
            "The per-call `openrouter_call ...` lines stay on stderr; tee them "
            "into the same file."
        ),
    )
    args = parser.parse_args()
    BUDGET.cap_usd = args.max_usd
    if args.log is not None and not args.raw_response and not args.repin:
        # Runbook rule b: a paid invocation that writes no log header counts as
        # not having happened.
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a", encoding="utf-8") as handle:
            handle.write(
                f"=== Forced transcript ({args.event_draft.parent.name}, "
                f"{args.event_draft.stem}) {datetime.now().astimezone().date()}, "
                f"model {args.model}, cap {args.max_usd} ===\n"
            )
    raw = ""
    try:
        draft_data = _load_yaml(args.event_draft)
        draft = ForcedEventDraft.model_validate(draft_data)
        persona = draft.event_meta.persona_id
        outline_path = args.outline or (
            OUTLINE_DRAFTS / persona / "outline.yaml"
        )
        preferences_path = args.preferences or (
            PERSONAS_DIR / f"{persona}_preferences.yaml"
        )
        outline_data = _load_yaml(outline_path)
        script_check = validate_forced_event(
            draft_data,
            outline_data=outline_data,
            outline_path=outline_path,
            preferences=load_preference_matrix_yaml(preferences_path),
            persona=persona,
            operational_path=args.operational,
        )
        if not script_check.passed:
            raise ValueError("current event draft failed code validation:\n" + "\n".join(script_check.errors))
        user, draft = build_generation_context(args.event_draft, outline_path=outline_path)
        output = args.output or (
            OUTPUT_ROOT
            / draft.event_meta.persona_id
            / draft.event_meta.event_id
            / "transcript.yaml"
        )
        if args.repin:
            # No clearing pass: `pin_expected_contains` replaces every read pin
            # the world can answer for, and the pins it cannot -- an assertion
            # about a set -- are the ones only the author can make, so clearing
            # first would delete them and re-pin nothing in their place.
            generated = _load_yaml(output)
            pin_expected_contains(generated, draft, outline_path=outline_path)
        else:
            if args.raw_response:
                raw = args.raw_response.read_text(encoding="utf-8")
                if "\nRAW RESPONSE\n" in raw:
                    raw = raw.split("\nRAW RESPONSE\n", 1)[1]
            else:
                # Ledger §5 steps 1/2/10: key, spend headroom and a real-shape probe
                # before the first paid call. Worst case is `retries` (3) calls.
                # The probe is billed, so it runs inside `--max-usd` like any call.
                report = preflight_within_budget(
                    BUDGET, args.model, GENERATION_MAX_TOKENS, 3, log_path=args.log
                )
                print(
                    f"estimated ceiling = 1 transcript x 3 attempts x "
                    f"${report.cost_per_call_usd:.6f}/call = ${report.reservation_usd:.4f}"
                    + (f" (cap ${args.max_usd})" if args.max_usd is not None else ""),
                    file=sys.stderr,
                    flush=True,
                )
                raw = _call_openrouter(
                    system=(
                        _load_text(PROMPT_PATH)
                        + "\n\n"
                        + _load_text(DIALOGUE_NATURALNESS_PATH)
                    ),
                    user=user,
                    model=args.model,
                    temperature=args.temperature,
                    seed=args.seed,
                )
            generated = json.loads(_strip_fences(raw))
            if not isinstance(generated, dict):
                raise ValueError("generated transcript must be a JSON object")
            _bind_authoritative_fields(
                generated,
                draft_path=args.event_draft,
                draft=draft,
                outline_path=outline_path,
            )
        transcript = ForcedEventTranscript.model_validate(generated)
        land_transcript(
            transcript,
            draft,
            output=output,
            candidate=_candidate_path(args.log, draft.event_meta.event_id),
            outline_path=outline_path,
        )
    except (
        OSError,
        RuntimeError,
        ValueError,
        ValidationError,
        ForcedEventTranscriptLoadError,
        json.JSONDecodeError,
        yaml.YAMLError,
    ) as exc:
        if raw:
            event_id = re.sub(r"[^a-z0-9_]+", "_", args.event_draft.stem.casefold())
            failure = _save_failure(event_id, raw, exc)
            print(f"Saved failure: {failure}", file=sys.stderr)
        print(exc, file=sys.stderr)
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
