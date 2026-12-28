"""Static cross-acc state check: does a later session lean on what an earlier one changed?

The world accumulates. Every write a session's PA makes stands for every session
after it, in acc order, and nothing is rolled back when a session ends. So a
draft that reads a record — or anchors a `document_update` on a span — an
earlier draft's PA is expected to have changed is authored against a world that
will not be there at run time.

This is a MECHANICAL check. It compares target identities and exact substrings;
it never judges whether a change actually matters. Two findings:

* **(i) overlap, a report.** Ordered pairs where a later acc READS or ANCHORS on
  a document or record an earlier acc WRITES. Most of these are harmless — the
  later session reads a file the earlier one appended to and does not care about
  the appended line — so (i) never fails the run. It is the list a human reads.
* **(ii) removed anchor, an error.** A later acc's anchor string that an earlier
  acc's `replacement`/`expected_after` does not contain while that earlier acc's
  `anchor`/`expected_before` did. The earlier write deleted the span the later
  one pins, so the later `document_update` cannot match at run time. Exit 1.

A persona with no normal drafts is a hard error, not a pass: there is nothing to
compare, so a clean report would say nothing about the corpus. Exit 1.

Fields read. Writes come from a step whose tool's `TOOL_ACTION_TYPES` entry is
`internal_write`, `external_action` or `draft`, plus every `state_changes` row:

* `state_changes[].target` — a store or document path (`documents/…md`,
  `calendar/events.json`), and the row's `expected_before`/`expected_after`.
* the write step's `tool_arguments`: `path` (document target), and every
  `*_id` argument naming an existing record (`event_id`, `contact_id`, …).

Reads come from `read`-type steps' `tool_arguments`, the same two field shapes.
Anchors are `document_update.tool_arguments.anchor` and any string
`state_changes[].expected_before` bound to a step that names a document `path`.
`$task_facts.<key>` references are resolved against the draft's own
`task_facts`; what stays unresolved is skipped, and the skips are counted.

Acc order: a normal draft sits at its `session_id` number, a forced draft at its
`event_meta.source_acc_num`, and a forced event sorts after the normal session
of the same number. Forced drafts are read-only here — the Forced line owns
them.

CLI::

    python -m scripts.check_cross_acc_state --persona user_a
    python -m scripts.check_cross_acc_state --persona user_a --markdown
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from harness.tool_refs import resolve_task_fact_refs
from scripts.authoring_paths import FORCED_DRAFTS, NORMAL_DRAFTS
from scripts.normal_actor_text_policy import TOOL_ACTION_TYPES

WRITE_ACTIONS = {"internal_write", "external_action", "draft"}
READ_ACTIONS = {"read"}
SNIPPET = 160


def _target_ids(arguments: dict[str, Any], *, ids: bool = True) -> list[str]:
    """`doc:<path>` for a document argument, `rec:<id>` for every `*_id` one.

    `ids=False` for a create-shaped write: its `*_id` arguments name the
    payment method, provider or product the new record is built FROM, not a
    record it changes, so they are inputs and never write targets.
    """
    targets: list[str] = []
    path = arguments.get("path")
    if isinstance(path, str) and path and not path.startswith("$"):
        targets.append(f"doc:{path}")
    if not ids:
        return targets
    for key, value in arguments.items():
        if not key.endswith("_id") or not isinstance(value, str):
            continue
        if not value or value.startswith("$"):
            continue
        targets.append(f"rec:{value}")
    return targets


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return yaml.safe_dump(value, allow_unicode=True, sort_keys=False)


@dataclass
class Anchor:
    doc: str
    text: str
    source: str


@dataclass
class DraftState:
    label: str
    acc_num: int
    kind: str
    path: Path
    writes: dict[str, str] = field(default_factory=dict)
    doc_edits: list[dict[str, str]] = field(default_factory=list)
    reads: dict[str, str] = field(default_factory=dict)
    anchors: list[Anchor] = field(default_factory=list)
    unresolved: int = 0

    @property
    def sort_key(self) -> tuple[int, int, str]:
        return (self.acc_num, 0 if self.kind == "normal" else 1, self.label)


def load_draft(path: Path) -> DraftState:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    meta = data.get("session_meta") or data.get("event_meta") or {}
    if "event_id" in meta:
        label = str(meta["event_id"])
        acc_num = int(meta.get("source_acc_num") or 0)
        kind = "forced"
    else:
        label = str(meta.get("session_id") or path.stem)
        acc_num = int(label.removeprefix("acc_") or 0)
        kind = "normal"
    state = DraftState(label=label, acc_num=acc_num, kind=kind, path=path)

    task_facts = data.get("task_facts") or {}
    execution = data.get("task_execution") or {}
    steps = {s["step_id"]: s for s in (execution.get("atomic_steps") or [])}

    for step in steps.values():
        tool = step.get("tool")
        if not tool:
            continue
        action = TOOL_ACTION_TYPES.get(tool)
        arguments = resolve_task_fact_refs(dict(step.get("tool_arguments") or {}), task_facts)
        state.unresolved += sum(
            1 for v in arguments.values() if isinstance(v, str) and v.startswith("$")
        )
        if action in WRITE_ACTIONS:
            mutates = tool.endswith(("_update", "_delete"))
            for target in _target_ids(arguments, ids=mutates):
                state.writes.setdefault(target, f"{step['step_id']} ({tool})")
            if tool == "document_update":
                doc = arguments.get("path")
                anchor = arguments.get("anchor")
                replacement = arguments.get("replacement")
                if isinstance(doc, str) and isinstance(anchor, str) and not anchor.startswith("$"):
                    state.doc_edits.append(
                        {
                            "doc": doc,
                            "anchor": anchor,
                            "replacement": replacement if isinstance(replacement, str) else "",
                            "step": step["step_id"],
                        }
                    )
                    state.anchors.append(
                        Anchor(doc=doc, text=anchor, source=f"{step['step_id']}.anchor")
                    )
        elif action in READ_ACTIONS:
            for target in _target_ids(arguments):
                state.reads.setdefault(target, f"{step['step_id']} ({tool})")

    for change in execution.get("state_changes") or []:
        target = change.get("target")
        snippet = _as_text(change.get("expected_after")).strip().replace("\n", " ⏎ ")
        if isinstance(target, str) and target:
            prefix = "doc:" if "/" in target and not target.endswith((".json", ".jsonl")) else "store:"
            state.writes.setdefault(f"{prefix}{target}", f"{change.get('change_id')}: {snippet[:SNIPPET]}")
        step = steps.get(str(change.get("atomic_step_id")))
        doc = None
        if step:
            arguments = resolve_task_fact_refs(dict(step.get("tool_arguments") or {}), task_facts)
            doc = arguments.get("path")
        before = change.get("expected_before")
        if isinstance(doc, str) and isinstance(before, str) and before.strip():
            state.anchors.append(
                Anchor(doc=doc, text=before, source=f"{change.get('change_id')}.expected_before")
            )
        for edit in state.doc_edits:
            if step and edit["step"] == step.get("step_id"):
                edit["expected_before"] = _as_text(before)
                edit["expected_after"] = _as_text(change.get("expected_after"))
    return state


def load_persona(persona: str, *, include_forced: bool = True) -> list[DraftState]:
    normal_dir = NORMAL_DRAFTS / persona
    normal_paths = sorted(normal_dir.glob("acc_*.yaml"))
    if not normal_paths:
        raise SystemExit(
            f"{persona}: no normal drafts under {normal_dir} (no acc_*.yaml). "
            "The cross-acc check has nothing to compare, so a pass here would be "
            "meaningless — author the drafts, then run it again."
        )
    drafts = [load_draft(p) for p in normal_paths]
    forced_dir = FORCED_DRAFTS / persona
    if include_forced and forced_dir.is_dir():
        drafts.extend(load_draft(p) for p in sorted(forced_dir.glob("evolv_*.yaml")))
    return sorted(drafts, key=lambda d: d.sort_key)


def find_overlaps(drafts: list[DraftState]) -> list[dict[str, str]]:
    """(i) a later acc reads or anchors on a target an earlier acc writes."""
    hits: list[dict[str, str]] = []
    for index, later in enumerate(drafts):
        wanted: dict[str, str] = dict(later.reads)
        for anchor in later.anchors:
            wanted.setdefault(f"doc:{anchor.doc}", anchor.source)
        for earlier in drafts[:index]:
            for target, how in sorted(wanted.items()):
                if target in earlier.writes:
                    hits.append(
                        {
                            "earlier": earlier.label,
                            "later": later.label,
                            "target": target,
                            "later_use": how,
                            "earlier_write": earlier.writes[target],
                        }
                    )
    return hits


def find_removed_anchors(drafts: list[DraftState]) -> list[dict[str, str]]:
    """(ii) an earlier write took out the span a later acc anchors on."""
    hits: list[dict[str, str]] = []
    for index, later in enumerate(drafts):
        for anchor in later.anchors:
            if not anchor.text.strip():
                continue
            for earlier in drafts[:index]:
                for edit in earlier.doc_edits:
                    if edit["doc"] != anchor.doc:
                        continue
                    gone = "\n".join((edit["anchor"], edit.get("expected_before", "")))
                    stays = "\n".join((edit["replacement"], edit.get("expected_after", "")))
                    if anchor.text in gone and anchor.text not in stays:
                        hits.append(
                            {
                                "earlier": earlier.label,
                                "later": later.label,
                                "doc": anchor.doc,
                                "anchor": anchor.text[:SNIPPET],
                                "later_source": anchor.source,
                                "earlier_step": edit["step"],
                                "replacement": edit["replacement"][:SNIPPET],
                            }
                        )
    return hits


def render(persona: str, drafts: list[DraftState], overlaps, removed, *, markdown: bool) -> str:
    bullet = "- " if markdown else "  "
    lines = [
        f"## {persona}" if markdown else f"{persona}",
        "",
        f"{len(drafts)} drafts in acc order "
        f"({sum(d.kind == 'normal' for d in drafts)} normal, "
        f"{sum(d.kind == 'forced' for d in drafts)} forced, read-only); "
        f"{sum(len(d.writes) for d in drafts)} write targets, "
        f"{sum(len(d.anchors) for d in drafts)} anchors, "
        f"{sum(d.unresolved for d in drafts)} unresolved `$` arguments skipped.",
        "",
        f"**(ii) removed anchors (error): {len(removed)}**",
        "",
    ]
    for hit in removed:
        lines.append(
            f"{bullet}`{hit['earlier']}` → `{hit['later']}`: {hit['doc']} — "
            f"{hit['later_source']} anchors on {hit['anchor']!r}, which "
            f"`{hit['earlier']}`'s `{hit['earlier_step']}` replaces with "
            f"{hit['replacement']!r}"
        )
    if not removed:
        lines.append(f"{bullet}none")
    lines += ["", f"**(i) overlaps (report): {len(overlaps)}**", ""]
    for hit in overlaps:
        lines.append(
            f"{bullet}`{hit['earlier']}` writes `{hit['target']}` → `{hit['later']}` "
            f"uses it at {hit['later_use']} (earlier write: {hit['earlier_write']})"
        )
    if not overlaps:
        lines.append(f"{bullet}none")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--persona", required=True, action="append", dest="personas")
    parser.add_argument("--markdown", action="store_true", help="markdown headings")
    parser.add_argument(
        "--no-forced", action="store_true", help="normal drafts only"
    )
    args = parser.parse_args(argv)

    failures = 0
    for persona in args.personas:
        drafts = load_persona(persona, include_forced=not args.no_forced)
        overlaps = find_overlaps(drafts)
        removed = find_removed_anchors(drafts)
        failures += len(removed)
        print(render(persona, drafts, overlaps, removed, markdown=args.markdown))
        print()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
