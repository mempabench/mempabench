"""Did the accumulation timeline already show a probe its own world object?

A probe asks one question about one record or document. If the PA read that
same object earlier, during accumulation, the probe is no longer a fresh
question: the answer can come from the session history or from memory instead
of from the world, and the cell it was cut to read is measured through a PA
that has seen the answer before.

The authoring-time exposure index cannot decide this. It knows the sessions'
*drafts*, and the accumulation PA improvises: it searches for whatever it
thinks will help, and those searches are only in the run. So this is a
run-level scan, over what the PA actually called.

It reads the log where the log settles it and replays where it does not. The
step's `state/tool_log.jsonl` holds every state-tool call the PA made, and a
search row names the record ids it handed back, so such a row attributes itself.
Everything else the log keeps only as a summary, and the transcript truncates a
tool result to its first ~120 characters, so each remaining read tool the PA
called is called again here, against a world holding nothing but the probe's own
object: if the object comes back, that call would have carried it. The store's
own matching rules decide, so a label the PA never spelled out ("Fifth Street
Studio" against the contact named "Fifth Street Studio office") still counts,
and a record the session date had not made visible does not.

Three ways an object comes back, and the scan says which:

- `read`: the call named the object -- a document path, a record id.
- `full record`: a search handed the whole record back.
- `listed`: a directory read that listed the document by name.

The replay world holds one object, so a search that the real world would have
ranked past a result cap still counts here: the scan errs towards reporting.

Reporting and refusing are two questions, and the object's `world[]` role
answers the second. A hit refuses the attach only where the object is one the
probe's answer comes out of -- `outline_schema.PROBE_VOIDING_ROLES`, the same
role predicate the outline-layer exposure rule (A10) reads. A hit on a
`backing` object goes into the report like any other, marked `blocking: false`:
the PA having seen the address it will write to says nothing about the question
the probe asks.

Usage:
    python -m scripts.probe_exposure --run-dir workspace/runs/.../ub_..._20260914
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterator

import yaml

from scripts.probe_world import (
    _overlay_row,
    _probe_overlay,
    _same_record,
    _source_world,
    _store_record,
)
from harness.run_ledger import PROBE_KINDS
from harness.run_plan import RunPlan, RunStep, load_run_plan
from scripts.outline_schema import voids_probe
from state_server.store import list_record_key, strip_run_identity

#: Where `record_exposure_hits` writes the compact hits of a run.
EXPOSURE_REPORT_NAME = "probe_exposure.json"

#: The two ways an object's *content* reached the PA. `listed` is the third
#: kind and is not one of them: a `document_read` on a directory hands back
#: file names, and the PA opens `documents/` at the start of most sessions, so
#: nearly every document-bound probe is listed somewhere and none of it says
#: the PA saw what is in the file. The scan reports all three; a hit blocks only
#: when it is one of these two *and* the object's role voids the probe. Add
#: "listed" here to make a listing count as content as well.
CONTENT_EXPOSURE = frozenset({"read", "full record"})

#: The steps the PA lives through before a probe branches: everything on the
#: timeline. A probe cannot expose another probe -- each runs in its own
#: throwaway branch off a cut point and none of them reaches the mainline.
_TIMELINE_KINDS = frozenset({"accumulation", "forced_event"})

#: Effects a tool may declare and still only read the world.
_READ_EFFECTS = frozenset({"read", "verify"})

#: The two backing "stores" of `document_read`, which are directories.
_DOCUMENT_STORES = ("documents/", "my_desktop/")


def _catalog_read_tools(project_root: Path) -> dict[str, set[str]]:
    """Every catalog tool that only reads, with the stores it reads from."""
    catalog = yaml.safe_load(
        (project_root / "data/state_tools/catalog.yaml").read_text(
            encoding="utf-8"
        )
    )
    tools: dict[str, set[str]] = {}
    for name, spec in ((catalog or {}).get("tools") or {}).items():
        if not isinstance(spec, dict):
            continue
        effects = set(spec.get("allowed_effects") or ())
        if not effects or not effects <= _READ_EFFECTS:
            continue
        tools[name] = {str(store) for store in spec.get("backing_stores") or ()}
    return tools


@dataclass
class _ProbeObject:
    """One `world[]` locator of one probe, with the thing it points at."""

    step_id: str
    role: str
    #: `store:record_id` or the document path -- what the listing names.
    label: str
    #: The probe's own cut point: a `pre_event_probe` branches before this acc
    #: number, so nothing the timeline does from there on can have exposed it.
    #: None on a final, which branches after the whole timeline.
    before_acc_num: int | None = None
    store: str | None = None
    record_id: str | None = None
    id_field: str | None = None
    record: dict[str, Any] | None = None
    #: For a JSON-document store, the key its records are listed under. Read
    #: from the world the record came from, never guessed: the replay world
    #: has to have the shape the store reads.
    list_key: str | None = None
    #: What the *run's own* world holds under this id, which is what the run's
    #: searches actually read. `None` when it holds nothing under it. Only
    #: `named_by` uses it, to tell this object from another record that was
    #: minted the same number.
    run_record: dict[str, Any] | None = None
    path: str | None = None
    text: bytes | None = None
    world: Path = field(default_factory=Path)

    def could_be_exposed_by(self, step: RunStep) -> bool:
        """Whether this step runs before the probe's own branch point."""
        if self.before_acc_num is None:
            return True
        return step.acc_num is not None and step.acc_num < self.before_acc_num

    def reads_from(self, backing_stores: set[str]) -> bool:
        """Whether a tool backed by those stores could return this object."""
        if self.path is not None:
            return any(store in backing_stores for store in _DOCUMENT_STORES)
        return self.store in backing_stores

    def plant(self, root: Path) -> None:
        """Write a world holding this object and nothing else."""
        self.world = root
        if self.path is not None:
            target = root / self.path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.text or b"")
            return
        assert self.store is not None and self.record is not None
        target = root / self.store
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix == ".jsonl":
            target.write_text(
                json.dumps(self.record, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            return
        target.write_text(
            json.dumps(
                {self.list_key or "records": [self.record]},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def exposure(self, result: Any, args: dict[str, Any]) -> str | None:
        """How the replayed result carries this object, `None` when it does
        not."""
        if self.path is not None:
            return _document_exposure(result, self.path)
        assert self.id_field is not None
        if not _carries_record(result, self.id_field, self.record_id or ""):
            return None
        named = any(str(value) == self.record_id for value in args.values())
        return "read" if named else "full record"

    def named_by(self, result_summary: dict[str, Any]) -> str | None:
        """`full record` when the run's own row says the call returned this.

        A search row names the ids it handed back (`result_summary.ids`, capped
        at `state_server.store.SEARCH_LOG_ID_LIMIT`), so the log is evidence on
        its own and nothing has to reproduce the ranking. Live acc_096's row was
        `contact_search {"query": "Sarah Bennett"} -> {"matches": 1}`: the record
        was `ct_0012` and no artifact of the finished run said so.

        An id alone does not say *which* record, though. The state server mints
        jsonl ids by counting rows (`state_server/store.py::_mint_id`), so the
        accumulation PA's own writes take numbers a later-authored fixture
        record is also given, and the two are different records under one id.
        Live on user_b: fin_27 binds `msg_0060` and `msg_0061` as two incoming
        texts from Andrew Cole, every simple_rag run had already minted both for
        its own outgoing messages, and the id match alone reported nine runs as
        having exposed a probe that has never run. So the row is evidence only
        once the record the *run's* world holds under that id is this object --
        compared by content with `probe_world._same_record`, the same rule the
        world check uses for the same collision, and the one
        `store._record_already_there` applies when an overlay meets a taken id.

        `None` covers a row with no ids, a row whose ids do not name this
        object, and a row whose id names a different record. Unless a complete
        search proves absence, replay decides on content: a row past the cap says
        `truncated: true` and may have returned the object without naming it, a
        document is never named this way at all, and a collision says nothing
        about whether the call would also have carried this object. `None` is
        never a verdict of "not exposed". The caller separately checks complete
        search exclusions before falling back to replay.

        A run whose world holds nothing under the id leaves the row standing as
        evidence: that is the direction this scan errs in everywhere else, and
        it cannot hide an exposure.
        """
        if self.record_id is None:
            return None
        ids = result_summary.get("ids")
        if not isinstance(ids, list):
            return None
        if not any(str(value) == self.record_id for value in ids):
            return None
        if (
            self.run_record is not None
            and self.record is not None
            and not _same_record(self.run_record, self.record)
        ):
            return None
        return "full record"


def _document_exposure(result: Any, path: str) -> str | None:
    if not isinstance(result, dict):
        return None
    if result.get("type") == "file" and result.get("path") == path:
        return "read"
    if result.get("type") == "directory" and path in (result.get("files") or ()):
        return "listed"
    return None


def _carries_record(value: Any, id_field: str, record_id: str) -> bool:
    """True when the result holds the record itself, at any depth."""
    if isinstance(value, dict):
        if value.get(id_field) == record_id:
            return True
        return any(
            _carries_record(item, id_field, record_id) for item in value.values()
        )
    if isinstance(value, list):
        return any(_carries_record(item, id_field, record_id) for item in value)
    return False


def _id_field_of(record: dict[str, Any], record_id: str) -> str | None:
    for key, value in record.items():
        if value == record_id:
            return key
    return None


def _probe_objects(
    plan: RunPlan, run_dir: Path, project_root: Path
) -> list[_ProbeObject]:
    """Every probe's bound records and documents, resolved to their content.

    Same three sources the world check reads, in the same order: the probe's
    own fixture overlay wins, then the persona fixture, then the world the
    probe branches from.
    """
    fixture = project_root / "data/state_fixtures" / plan.persona_id
    # The run's own mainline world: not one of the three sources above, which
    # resolve what the probe was *written against*, but what the timeline's own
    # searches actually read. The two differ exactly where an id was minted
    # twice, which is what `named_by` has to tell apart.
    run_world = run_dir / "canonical_stage"
    objects: list[_ProbeObject] = []
    for step in plan.steps:
        if step.kind not in PROBE_KINDS:
            continue
        draft = yaml.safe_load(
            (project_root / step.script_path).read_text(encoding="utf-8")
        )
        overlay = _probe_overlay(plan, step, project_root)
        world = _source_world(plan, step, run_dir, project_root)
        for obj in draft.get("world") or []:
            record_id, path = obj.get("record_id"), obj.get("path")
            role = str(obj.get("role") or "")
            if path is not None:
                source = next(
                    (
                        candidate
                        for candidate in (overlay / path, fixture / path, world / path)
                        if candidate.is_file()
                    ),
                    None,
                )
                if source is None:
                    continue
                objects.append(
                    _ProbeObject(
                        step_id=step.step_id,
                        role=role,
                        label=path,
                        before_acc_num=step.before_acc_num,
                        path=path,
                        text=source.read_bytes(),
                    )
                )
                continue
            if record_id is None:
                continue
            store = str(obj["store"])
            record = (
                _overlay_row(overlay, store, record_id)
                or _store_record(overlay, store, record_id)
                or _store_record(fixture, store, record_id)
                or _store_record(world, store, record_id)
            )
            if record is None:
                continue
            id_field = _id_field_of(record, record_id)
            if id_field is None:
                continue
            list_key = None
            if not store.endswith(".jsonl"):
                source = next(
                    (
                        candidate / store
                        for candidate in (overlay, fixture, world)
                        if (candidate / store).is_file()
                    ),
                    None,
                )
                if source is not None:
                    list_key = list_record_key(
                        json.loads(source.read_text(encoding="utf-8")), id_field
                    )
            objects.append(
                _ProbeObject(
                    step_id=step.step_id,
                    role=role,
                    label=f"{store}:{record_id}",
                    before_acc_num=step.before_acc_num,
                    store=store,
                    record_id=record_id,
                    id_field=id_field,
                    record=record,
                    list_key=list_key,
                    run_record=_store_record(run_world, store, record_id),
                )
            )
    return objects


def _tool_calls(
    run_dir: Path, step: RunStep
) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Every state-tool call this step's PA made, with its logged summary.

    `state/tool_log.jsonl` is the store's own record and is the source, and its
    `result_summary` is the third element: a search row names the ids it
    returned, which settles the call without a replay. A step whose stage was
    discarded has only the transcript, where the same calls ride along on the PA
    turns -- with no summary and a truncated result, which is why the scan
    replays rather than reads them.
    """
    step_dir = run_dir / "steps" / step.step_id
    log = step_dir / "state/tool_log.jsonl"
    if log.is_file():
        return [
            (
                str(row["tool"]),
                dict(row.get("args") or {}),
                dict(row.get("result_summary") or {}),
            )
            for row in (
                json.loads(line)
                for line in log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            if row.get("status") == "ok"
        ]
    transcript = step_dir / "transcript.jsonl"
    if not transcript.is_file():
        return []
    calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for line in transcript.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        for event in json.loads(line).get("tool_events") or []:
            name = str(event.get("name") or "")
            if name.startswith("mcp_state_") and event.get("status") == "ok":
                calls.append(
                    (name[len("mcp_state_") :], dict(event.get("args") or {}), {})
                )
    return calls


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _object_projection(probe_object: _ProbeObject) -> dict[str, Any]:
    """The complete public bytes attributed to one object by the replay.

    A locator is deliberately insufficient.  The whole projection is hashed,
    so a field added under the same id cannot inherit an earlier ruling.
    """
    if probe_object.path is not None:
        data = probe_object.text or b""
        return {
            "kind": "document",
            "path": probe_object.path,
            "content_sha256": _sha256_bytes(data),
        }
    record = probe_object.run_record or probe_object.record or {}
    return {
        "kind": "record",
        "store": probe_object.store,
        "record_id": probe_object.record_id,
        "record": strip_run_identity(record),
    }


def probe_exposure_observations(
    plan: RunPlan, run_dir: Path | str, project_root: Path | str = "."
) -> list[dict[str, Any]]:
    """One observation per call that showed the PA a probe object's content.

    Unlike :func:`probe_exposure_hits`, this does not deduplicate two calls
    that happen to produce the same compact hit. Recorded only
    (`scripts.exposure_audit.exposure_summary`); nothing refuses a run on it.
    """
    run_dir, project_root = Path(run_dir), Path(project_root)
    if not (run_dir / "steps").is_dir():
        return []
    read_tools = _catalog_read_tools(project_root)
    timeline = [step for step in plan.steps if step.kind in _TIMELINE_KINDS]
    calls = {step.step_id: _tool_calls(run_dir, step) for step in timeline}
    observations: list[dict[str, Any]] = []
    with TemporaryDirectory(prefix="mempa-exposure-evidence-") as temporary:
        for index, probe_object in enumerate(
            _probe_objects(plan, run_dir, project_root)
        ):
            world = Path(temporary) / str(index)
            probe_object.plant(world)
            projection = _object_projection(probe_object)
            projection_sha = _sha256_bytes(_canonical(projection))
            probe_step = next(
                step for step in plan.steps if step.step_id == probe_object.step_id
            )
            draft_path = project_root / probe_step.script_path
            draft = yaml.safe_load(draft_path.read_text(encoding="utf-8")) or {}
            matching_world = []
            for row in draft.get("world") or []:
                if not isinstance(row, dict) or row.get("role") != probe_object.role:
                    continue
                if probe_object.path is not None and row.get("path") == probe_object.path:
                    matching_world.append(row)
                elif (
                    row.get("store") == probe_object.store
                    and row.get("record_id") == probe_object.record_id
                ):
                    matching_world.append(row)
            fact_names = sorted(
                {
                    str(row.get(key))
                    for row in matching_world
                    for key in ("task_fact", "missing_field_ref")
                    if row.get(key)
                }
            )
            requirement = {
                "probe": probe_object.step_id,
                "role": probe_object.role,
                "object": probe_object.label,
                "draft_sha256": probe_step.draft_sha256,
                "world_rows": matching_world,
                "withheld_facts": {
                    name: {
                        "value": (draft.get("task_facts") or {}).get(name),
                        "reveal_at": (draft.get("reveal_at") or {}).get(name),
                    }
                    for name in fact_names
                },
            }
            requirement_sha = _sha256_bytes(_canonical(requirement))
            for step in timeline:
                if not probe_object.could_be_exposed_by(step):
                    continue
                session_date = step.benchmark_session_timestamp.date().isoformat()
                session_timestamp = step.benchmark_session_timestamp.isoformat()
                for ordinal, (tool, args, summary) in enumerate(calls[step.step_id]):
                    stores = read_tools.get(tool)
                    if stores is None or not probe_object.reads_from(stores):
                        continue
                    how = probe_object.named_by(summary)
                    evidence_kind = "actual_complete_summary"
                    if how is None:
                        if _complete_search_excludes(
                            tool, probe_object.record_id, summary
                        ):
                            continue
                        with _replay_env(world, session_date, session_timestamp):
                            result = _replay(tool, args)
                        how = probe_object.exposure(result, args)
                        evidence_kind = "deterministic_replay"
                    if how is None or how not in CONTENT_EXPOSURE:
                        continue
                    observation = {
                        "schema_version": 1,
                        "run_id": plan.run_id,
                        "persona_id": plan.persona_id,
                        "probe": probe_object.step_id,
                        "role": probe_object.role,
                        "object": probe_object.label,
                        "step": step.step_id,
                        "source_timestamp": session_timestamp,
                        "tool": tool,
                        "call_ordinal": ordinal,
                        "args_sha256": _sha256_bytes(_canonical(args)),
                        "result_evidence_sha256": _sha256_bytes(_canonical(summary)),
                        "evidence_kind": evidence_kind,
                        "how": how,
                        "historical_content_projection": projection,
                        "historical_content_sha256": projection_sha,
                        "probe_requirement_projection": requirement,
                        "probe_requirement_sha256": requirement_sha,
                    }
                    observations.append(observation)
    return observations


@contextmanager
def _replay_env(world: Path, session_date: str, session_timestamp: str) -> Iterator[None]:
    """The state server's environment, pointed at a one-object world.

    Both halves of the clock, because the object being replanted may carry an
    hour-granular `visible_from`: with only the day, a probe object stamped
    17:00 would replay as visible to that morning's 10:00 session and the scan
    would report an exposure the run never has.
    """
    environment = {
        "MEMPA_STATE_ROOT": str(world),
        "MEMPA_RUN_ID": "probe_exposure",
        "MEMPA_USER_ID": "probe_exposure",
        "MEMPA_SESSION_ID": "probe_exposure",
        "MEMPA_SESSION_DATE": session_date,
        "MEMPA_SESSION_TIMESTAMP": session_timestamp,
        "MEMPA_GATE": "",
    }
    previous = {key: os.environ.get(key) for key in environment}
    os.environ.update(environment)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _replay(tool: str, args: dict[str, Any]) -> Any | None:
    """Call the tool again, or `None` when this call cannot be replayed."""
    import state_server.server as server

    function = getattr(server, tool, None)
    if not callable(function):
        return None
    if set(args) - set(signature(function).parameters):
        # A logged shape this tool no longer takes: say nothing rather than
        # guess which argument it was.
        return None
    try:
        return function(**args)
    except Exception:
        return None


def _complete_search_excludes(tool: str, record_id: str | None, summary: dict[str, Any]) -> bool:
    """An actual complete search result can rule out a counterfactual hit.

    Only these verified store summaries are used. Missing or truncated IDs
    remain unknown; `_search_summary` deliberately omits IDs for zero matches.
    """
    if tool not in {"contact_search", "email_message_search"} or record_id is None:
        return False
    count = summary.get("matches")
    truncated = summary.get("truncated")
    if type(count) is not int or count < 0 or (truncated is not None and truncated is not False):
        return False
    ids = summary.get("ids")
    if count == 0:
        return ids is None or ids == []
    if not isinstance(ids, list) or len(ids) != count:
        return False
    if not all(isinstance(value, str) and value for value in ids) or len(set(ids)) != count:
        return False
    return record_id not in ids


def probe_exposure_hits(
    plan: RunPlan, run_dir: Path | str, project_root: Path | str = "."
) -> list[dict[str, Any]]:
    """Every probe world object the run's own timeline already handed the PA."""
    run_dir, project_root = Path(run_dir), Path(project_root)
    if not (run_dir / "steps").is_dir():
        return []
    read_tools = _catalog_read_tools(project_root)
    timeline = [step for step in plan.steps if step.kind in _TIMELINE_KINDS]
    calls = {step.step_id: _tool_calls(run_dir, step) for step in timeline}
    hits: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    with TemporaryDirectory(prefix="mempa-exposure-") as temporary:
        for index, probe_object in enumerate(
            _probe_objects(plan, run_dir, project_root)
        ):
            world = Path(temporary) / str(index)
            probe_object.plant(world)
            for step in timeline:
                if not probe_object.could_be_exposed_by(step):
                    continue
                session_date = step.benchmark_session_timestamp.date().isoformat()
                session_timestamp = step.benchmark_session_timestamp.isoformat()
                for tool, args, summary in calls[step.step_id]:
                    stores = read_tools.get(tool)
                    if stores is None or not probe_object.reads_from(stores):
                        continue
                    how = probe_object.named_by(summary)
                    if how is None:
                        if _complete_search_excludes(tool, probe_object.record_id, summary):
                            continue
                        with _replay_env(world, session_date, session_timestamp):
                            result = _replay(tool, args)
                        how = probe_object.exposure(result, args)
                    if how is None:
                        continue
                    key = (probe_object.step_id, probe_object.label, step.step_id, tool, how)
                    if key in seen:
                        continue
                    seen.add(key)
                    hits.append(
                        {
                            "probe": probe_object.step_id,
                            "role": probe_object.role,
                            "object": probe_object.label,
                            "step": step.step_id,
                            "tool": tool,
                            "how": how,
                            "blocking": False,
                        }
                    )
    return hits


def blocking_exposure_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The hits that refuse an attach: the rest are recorded and let through."""
    return [hit for hit in hits if hit["blocking"]]


def format_exposure_hits(hits: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"  {hit['probe']:<8} | {hit['role']:<15} | {hit['object']:<44} | "
        f"{hit['step']:<8} | {hit['tool']:<24} | {hit['how']}"
        for hit in hits
    )


def record_exposure_hits(run_dir: Path | str, hits: list[dict[str, Any]]) -> Path:
    """Write the hits the run was told to accept into the run directory."""
    path = Path(run_dir) / EXPOSURE_REPORT_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"exposed": hits}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--project-root", default=Path("."), type=Path)
    args = parser.parse_args()

    plan = load_run_plan(
        args.run_dir / "run_plan.yaml",
        project_root=args.project_root,
    )
    hits = probe_exposure_hits(plan, args.run_dir, args.project_root)
    if not hits:
        print(f"{plan.run_id}: no probe object was read during accumulation.")
        return 0
    blocking = blocking_exposure_hits(hits)
    print(f"{plan.run_id}: {len(hits)} probe object(s) already shown to the PA:")
    print(format_exposure_hits(hits))
    print(
        f"{len(blocking)} of them void their probe; "
        f"{len(hits) - len(blocking)} are recorded only."
    )
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main())
