#!/usr/bin/env python3
"""Generate probe outline entries into `Authoring/probe/outline/<persona>/outline.yaml`.

One entry per requested probe id, each the five blocks of
`scripts/probe_outline_schema.py` plus `errand`. Steps, per probe:

0. errand: looked up in the frozen probe deck (`scripts/probe_errand_deal.probe_errand_for`);
   the script never mints one.
1. material (script, no LLM): the errand's world object is the starting point; it must
   exist and be outside the exposure index (`scripts/probe_exposure_index`, the same
   builder A10 reads); the attribute's remaining ingredient roles are offered unexposed
   material from the errand's stores and the unexposed documents, minus everything an
   outline entry of another cell already binds (A11). No candidate ->
   `<failures>/<probe_id>__fixture_request.md` and the probe is skipped.
2. entry (LLM): `world` / `ask` / `answer`; the script fills `id` / `kind` / `cell` /
   `errand` / `clock` (finals take `meta.final_clock`).
3. validate at once with `scripts/validate_probe_outline` A1–A11; a failure is archived
   under `Authoring/probe/generation_failures/<persona>/` and fed back as a repair
   context, at most `--attempts-per-probe` times.
4. pre_event: copies its final's `world` and the neutrality wording, sets the clock one
   envelope before `before_acc`, adds `pairs_with` / `before_acc`; the LLM rewrites
   everything the clock touches — `ask.say`, `ask.background` and the whole `answer`
   block — for the pre's own world point (A14).
5. with all 33 entries present, `scripts/validate_probe_suite --outline` runs.

    PYTHONPATH=$(pwd) python scripts/generate_probe_outline.py --persona user_a \\
        [--probe-ids fin_01,pre_01] [--model M] [--max-usd 5] [--attempts-per-probe 3] \\
        [--resume] [--feedback notes.yaml] [--dry-run]

Imports the OpenRouter call (per-call token / second / USD log, wall-clock deadline,
`--max-usd` budget) from `scripts/generate_normal_session.py`; never modifies it.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import yaml
from pydantic import ValidationError

from data.personas.coverage import TAXONOMY
from harness.benchmark_clock import SESSION_ENVELOPE_MINUTES
from scripts.generate_normal_session import (
    BUDGET,
    GENERATION_MAX_TOKENS,
    _call_openrouter,
    _strip_fences,
    probe_definition,
)
from scripts.generate_outline import (
    PERSONAS_DIR,
    _capability_inventory,
    _persona_identity_for_prompt,
)
from scripts.openrouter_preflight import preflight_within_budget
from scripts.outline_schema import GATE_PAYLOAD_PARAMS
from scripts.preference_operational import resolve_attribute_bundle
from scripts.probe_errand_deal import PROBE_IDS, ProbeErrand, probe_errand_for
from scripts.probe_exposure_index import build_exposure_index
from scripts.probe_outline_schema import ProbeEntry, final_probe_id, split_cell
from scripts.resolve_probe_ground_truth import (
    PreEvent,
    load_resolved_gt,
    pre_events,
    resolved_gt_path,
    setting_for,
)
from scripts.self_view import self_view_names
from scripts.validate_outline import _INGREDIENT_REQUIREMENT, _ROLE_FLOOR, _required_parameters
from scripts.validate_probe_outline import (
    OUTWARD_STEP_ATTRIBUTE,
    PROBE_DRAFTS_ROOT,
    PROJECT_ROOT,
    TRIGGERED_ATTRIBUTE,
    _DOC_FOLDERS,
    _GATE_ATTRIBUTES,
    _acc_clocks,
    _load_yaml,
    RECOVERY_ATTRIBUTE,
    _overlay_records,
    locator_reuse_errors,
    _outward_tools,
    _store_domains,
    named_rows,
    parse_world_object,
    probe_outline_path,
    effective_overlay,
    probe_overlay_root,
    store_rows,
    validate_probe_outline,
)
from scripts.validate_probe_suite import validate_probe_outline_suite
from scripts.world_context import (
    TOOL_CATALOG_PATH,
    _CATALOG_FIELDS,
    _document_sections,
    _load_store,
    _visible,
    document_paths,
    world_context,
)

DEFAULT_MODEL = "google/gemini-3.8-flash"
PROMPT_PATH = PROJECT_ROOT / "data/scripts/prompts/probe_outline_system.md"
FAILURES_ROOT = PROJECT_ROOT / "Authoring/probe/generation_failures"
DRAFTS_ROOT = PROBE_DRAFTS_ROOT
FIXTURE_REQUEST_SUFFIX = "__fixture_request.md"

CallLLM = Callable[[str, str], str]


# --- ids ------------------------------------------------------------------


# --- inputs ---------------------------------------------------------------


@dataclass
class Inputs:
    persona: str
    outline_path: Path
    acc_outline: dict[str, Any]
    resolved_gt: dict[str, Any]
    deal: dict[str, ProbeErrand]
    #: `{"paths": set, "record_ids": set}`, the shape `validate_probe_outline` takes.
    exposure: dict[str, set[str]]
    failures_dir: Path
    drafts_root: Path = DRAFTS_ROOT
    #: Where `data/state_fixtures/<persona>/` (S0) is read from.
    project_root: Path = PROJECT_ROOT
    system_prompt: str = field(
        default_factory=lambda: PROMPT_PATH.read_text(encoding="utf-8")
    )

    def __post_init__(self) -> None:
        self.acc_clocks = _acc_clocks(self.acc_outline)
        self.pre_events = pre_events(self.resolved_gt)
        for probe_id, pre in self.pre_events.items():
            dealt = self.deal[probe_id].cell
            if dealt != pre.cell:
                raise ValueError(
                    f"{probe_id}: frozen deal says cell {dealt!r} but resolved_gt.yaml's "
                    f"evolving cells put {pre.cell!r} (event acc_{pre.event_acc:03d}) there"
                )
        for probe_id in PROBE_IDS:
            if probe_id.startswith("fin_") and final_probe_id(self.deal[probe_id].cell) != probe_id:
                raise ValueError(
                    f"{probe_id}: frozen deal cell {self.deal[probe_id].cell!r} belongs to "
                    f"{final_probe_id(self.deal[probe_id].cell)} by the id convention"
                )

    @property
    def s0_root(self) -> Path:
        return self.project_root / "data/state_fixtures" / self.persona

    def overlay_root(self, probe_id: str) -> Path:
        """The probe's second world root, same layout as S0; overlay wins on a path.

        `probe_overlay_root` is the one place the root is computed: a final that a
        pre_event probe pairs with overlays that pre's directory, as the runtime does.
        """
        return probe_overlay_root(
            self.persona, probe_id, pairs=self.pre_events, drafts_root=self.drafts_root
        )

    def errand_deal(self) -> dict[str, ProbeErrand]:
        return self.deal


def load_inputs(persona: str, *, outline_path: Path | None = None) -> Inputs:
    """Everything the CLI reads; tests build `Inputs` directly."""
    index, _ = build_exposure_index(persona)
    for session, errors in index.dry_run_errors.items():
        for error in errors:
            print(f"exposure dry-run {session}: {error}", file=sys.stderr, flush=True)
    return Inputs(
        persona=persona,
        outline_path=outline_path or probe_outline_path(persona),
        acc_outline=_load_yaml(PROJECT_ROOT / "Authoring/outline/drafts" / persona / "outline.yaml"),
        resolved_gt=load_resolved_gt(resolved_gt_path(persona)),
        deal={probe_id: probe_errand_for(persona, probe_id) for probe_id in PROBE_IDS},
        exposure={
            "paths": set(index.exposed_paths),
            "record_ids": set(index.exposed_record_ids),
        },
        failures_dir=FAILURES_ROOT / persona,
    )


# --- step 1: material -----------------------------------------------------


def _record_key(record: dict[str, Any]) -> str | None:
    """The id A5 accepts for a record: its `id`, else its first `*_id` value."""
    value = record.get("id")
    if isinstance(value, str):
        return value
    for key, value in record.items():
        if key.endswith("_id") and isinstance(value, str):
            return value
    return None


def _domain_of(store: str, domains: dict[str, str]) -> str | None:
    if store.startswith(_DOC_FOLDERS):
        return "documents"
    return domains.get(store)


def gate_tool_candidates() -> list[dict[str, Any]]:
    """Catalog tools with a required payload parameter, the only place a gate can sit."""
    catalog = yaml.safe_load(TOOL_CATALOG_PATH.read_text(encoding="utf-8"))["tools"]
    candidates = []
    for tool in sorted(catalog):
        params = sorted(set(_required_parameters(tool) or ()) & GATE_PAYLOAD_PARAMS)
        if params:
            candidates.append({"gate_tool": tool, "gate_params": params})
    return candidates


def outward_tool_candidates() -> list[str]:
    """Catalog tools an `autonomy_level` probe's outward step can call (A17): the ones
    whose `allowed_effects` reach outside the user's own records (`external_write`)."""
    return sorted(_outward_tools())


def _pool_needed(attribute: str) -> int:
    """How many real world objects (not task facts) the attribute's roles need."""
    if attribute == "solution_breadth":
        return 2
    if attribute == "capability_boundary":
        return 1
    return sum(
        floor for role, floor in _ROLE_FLOOR[attribute].items() if role != "missing_field"
    )


@dataclass
class Material:
    errand_objects: list[dict[str, Any]]
    #: Every `path` / `record_id` the entry may bind.
    candidate_paths: set[str]
    candidate_record_ids: set[str]
    context: dict[str, Any]


@dataclass
class FixtureRequest:
    missing: list[str]
    roles: str


def cross_file_errors(entry: dict[str, Any], outline_path: Path) -> list[str]:
    """The rows that compare an entry against the REST of the file, run at the gate.

    The per-entry gate validates `{"meta": ..., "probes": [entry]}` -- a file of one --
    so every cross-file row saw nothing to compare against and could not fire. fin_24
    and fin_18 both bound `GW-2027-01` and it surfaced only on full validation, after
    both had been written. `run` appends each entry as it goes, so the entries already
    accepted are on disk here and A11 can be asked the question it exists to answer.

    Only errors naming THIS entry are returned: a collision already present between two
    earlier entries is not this generation's to repair, and handing it to the repair
    prompt would ask the model to fix an entry it cannot see. An entry already on disk
    that no longer parses is skipped for the same reason -- full validation reports it.
    """
    others: list[ProbeEntry] = []
    for existing in outline_entries(outline_path).values():
        if existing.get("id") == entry.get("id"):
            continue
        try:
            others.append(ProbeEntry.model_validate(existing))
        except ValidationError:
            continue
    try:
        subject = ProbeEntry.model_validate(entry)
    except ValidationError:
        return []  # the single-entry validation below reports its own shape errors
    probe_id = subject.id
    return [
        error
        for error in locator_reuse_errors([*others, subject])
        if probe_id in error
    ]


def bound_by_other_cells(outline_path: Path, cell: str) -> set[str]:
    """A11: every `path` / `record_id` an outline entry of ANOTHER cell binds. A
    pre/final pair shares one cell, so same-cell entries share their material."""
    return {
        str(value)
        for entry in outline_entries(outline_path).values()
        if entry.get("cell") != cell
        for obj in entry.get("world") or []
        for key, value in obj.items()
        if key in ("path", "record_id")
    }


def dealt_to_other_cells(
    deal: dict[str, ProbeErrand], cell: str, domains: dict[str, str], root: Path
) -> set[str]:
    """A11 ahead of generation order: every locator the frozen deal deals to ANOTHER
    cell — record ids, documents and whole id-less store files.

    `bound_by_other_cells` sees only the entries that exist, so the cell generated
    first took a later cell's object and A11 failed once that later entry was written.
    A part that names a whole id-keyed store is not a locator: its records are, and
    which one that cell will bind is not known until it is generated."""
    taken: set[str] = set()
    for errand in deal.values():
        if errand.cell == cell:
            continue
        rows = named_rows(errand.world_object)
        for store, record_id in parse_world_object(errand.world_object, domains):
            if record_id is not None:
                taken.add(record_id)
            elif store.startswith(_DOC_FOLDERS) or store_rows(
                (root,), store, rows.get(store, ())
            ):
                taken.add(store)
    return taken


def select_material(
    inputs: Inputs, probe_id: str, cell: str, clock: dict[str, Any]
) -> Material | FixtureRequest:
    """Step 1. Starts from the errand's objects, fills roles from unexposed material."""
    _, attribute = split_cell(cell)
    errand = inputs.deal[probe_id]
    domains = _store_domains()
    session_date = datetime.fromisoformat(clock["date"]).date()
    exposed_paths, exposed_ids = inputs.exposure["paths"], inputs.exposure["record_ids"]
    overlay = inputs.overlay_root(probe_id)

    def resolve(rel: str) -> Path | None:
        for root in (overlay, inputs.s0_root):
            if (root / rel).is_file():
                return root / rel
        return None

    def records_of(store: str) -> list[dict[str, Any]]:
        """The store's records as the probe's PA will see them: the probe's own
        `fixture/records.jsonl` overlay first, then S0.

        The outline layer reads the same two sources the validator's `_records` and
        the run itself read (A5: "S0 or the probe's overlay"), so a record minted for
        a probe is a candidate here instead of reading as a missing world object.
        """
        rows = _overlay_records(inputs.persona, probe_id, store)
        rows.extend(
            record
            for record in _load_store(inputs.s0_root, store) or ()
            if isinstance(record, dict)
        )
        return rows

    errand_objects: list[dict[str, Any]] = []
    missing: list[str] = []
    exposed: list[str] = []
    stores: list[str] = []
    named_docs: list[str] = []
    named_files: list[str] = []
    rows_named = named_rows(errand.world_object)
    for store, record_id in parse_world_object(errand.world_object, domains):
        file = resolve(store)
        if file is None:
            missing.append(store)
            continue
        if record_id is None and store.startswith(_DOC_FOLDERS):
            if store in exposed_paths:
                exposed.append(store)
            named_docs.append(store)
            errand_objects.append(
                {"path": store, "text": file.read_text(encoding="utf-8")}
            )
            continue
        rows = (
            store_rows((inputs.s0_root,), store, rows_named.get(store, ()))
            if record_id is None
            else []
        )
        if rows:
            # An id-less store the errand names rows of: one whole-file locator (A11),
            # bound by `path` like a document, with those rows as what it is about.
            if store in exposed_paths:
                exposed.append(store)
            named_files.append(store)
            label = _CATALOG_FIELDS[store][0]
            errand_objects.append(
                {"path": store, "named_rows": [str(row[label]) for row in rows], "rows": rows}
            )
            continue
        if store not in stores:
            stores.append(store)
        if record_id is None:
            # A whole store: its unexposed records are the candidates.
            continue
        records = [
            record
            for record in records_of(store)
            if _record_key(record) == record_id
        ]
        if not records:
            missing.append(f"{store} {record_id}")
        elif record_id in exposed_ids:
            exposed.append(f"{store} {record_id}")
        else:
            errand_objects.append({"store": store, "record_id": record_id, "record": records[0]})
    if exposed:
        raise ValueError(
            f"{probe_id}: the frozen errand's world object(s) {exposed} are in the exposure "
            "index; the probe deck promised unexposed objects, re-deal before generating"
        )

    # Unexposed, visible records of the errand's stores; unexposed documents' digests.
    # Minus what another cell's probe already binds -- the errand's own objects are
    # always candidates, whoever else binds them.
    candidate_ids: set[str] = {
        obj["record_id"] for obj in errand_objects if "record_id" in obj
    }
    taken = (
        bound_by_other_cells(inputs.outline_path, cell)
        | dealt_to_other_cells(inputs.deal, cell, domains, inputs.s0_root)
    ) - candidate_ids - set(named_docs) - set(named_files)
    for store in stores:
        for record in records_of(store):
            key = _record_key(record)
            if (
                key is not None
                and key not in exposed_ids
                and key not in taken
                and _visible(store, record, session_date)
            ):
                candidate_ids.add(key)
    documents: dict[str, Any] = {}
    for rel in document_paths(inputs.persona, project_root=inputs.project_root):
        if rel in exposed_paths or rel in named_docs or rel in taken:
            continue
        documents[rel] = _document_sections((inputs.s0_root / rel).read_text(encoding="utf-8"))
    if overlay.is_dir():
        for path in overlay.rglob("*"):
            rel = path.relative_to(overlay).as_posix()
            if (
                path.is_file()
                and rel.startswith(_DOC_FOLDERS)
                and rel not in named_docs
                and rel not in taken
            ):
                documents[rel] = _document_sections(path.read_text(encoding="utf-8"))
    candidate_paths = set(named_docs) | set(named_files) | set(documents)

    if missing or len(candidate_ids) + len(candidate_paths) < _pool_needed(attribute):
        return FixtureRequest(missing=missing, roles=_INGREDIENT_REQUIREMENT[attribute])

    context = world_context(
        inputs.persona,
        domains=sorted({d for s in stores + named_docs if (d := _domain_of(s, domains))}),
        session_date=session_date,
        hour=int(clock["hour"]),
        named_paths=named_docs,
        project_root=inputs.project_root,
    )
    context["world_records"] = {
        store: [
            record
            for record in context["world_records"].get(store, [])
            if not isinstance(record, dict) or _record_key(record) in candidate_ids
        ]
        for store in stores
    }
    context["documents"] = {
        obj["path"]: obj["text"] for obj in errand_objects if "text" in obj
    }
    context["document_digests"] = documents
    return Material(
        errand_objects=errand_objects,
        candidate_paths=candidate_paths,
        candidate_record_ids=candidate_ids,
        context=context,
    )


def write_fixture_request(
    inputs: Inputs, probe_id: str, cell: str, request: FixtureRequest
) -> Path:
    errand = inputs.deal[probe_id]
    path = inputs.failures_dir / f"{probe_id}{FIXTURE_REQUEST_SUFFIX}"
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay = inputs.overlay_root(probe_id)
    path.write_text(
        f"# Fixture request: {probe_id} ({cell})\n\n"
        f"errand: {errand.errand_id}\ntask: {errand.task}\n"
        f"world_object: {errand.world_object}\n\n"
        f"## Missing world objects\n\n"
        + ("".join(f"- {item}\n" for item in request.missing) or "- (none)\n")
        + f"\n## Roles to fill\n\n{request.roles}\n\n"
        f"Put the document(s) under {overlay}/ (same relative layout as S0; never a "
        f"jsonl store), then rerun with --resume --probe-ids {probe_id}.\n",
        encoding="utf-8",
    )
    return path


# --- step 2: the LLM entry ------------------------------------------------


def _attribute_payload(cell: str) -> dict[str, Any]:
    bundle = resolve_attribute_bundle(target_cell=cell)
    _, attribute = split_cell(cell)
    return {
        "operational_heading": bundle.operational_heading,
        "operational_definition": bundle.operational_definition,
        "settings": [
            {"name": item.name, "behavior": item.behavior} for item in bundle.setting_definitions
        ],
        "attribute_constraints": bundle.attribute_constraints,
        "shared_probe_invariant": bundle.shared_probe_invariant,
        # The acc outline ships one probe-table row per target cell
        # (`generate_outline._preference_definitions`): the shape the request must
        # take and the shapes that are not a probe at all. Ship only this
        # attribute's row, so each entry sees the row it is measured on.
        "probe_table": probe_definition(attribute),
    }


def _persona_payload(persona: str, probe_id: str) -> dict[str, Any]:
    """The persona-level keys the acc outline prompt carries and the probe line dropped.

    `capability_inventory` is the closed tool + fixture list (acc
    `generate_outline._capability_inventory`): every probe gets it, not only the
    gated attributes that were handed `gate_tool_candidates`, because an
    `answer.by_setting` path that names an action no catalog tool performs is
    unrunnable at every setting. `self_view_names` is how the person refers to
    each thing they own, and `persona_identity` is who they are.
    """
    overlay = effective_overlay(
        persona,
        probe_id,
        gt_pairs=pre_events(load_resolved_gt(resolved_gt_path(persona))),
    )
    return {
        "capability_inventory": _capability_inventory(persona),
        "self_view_names": self_view_names(
            persona,
            probe_id=probe_id,
            overlay_owner=overlay.owner_probe_id,
            overlay_root=overlay.root,
        ),
        "persona_identity": _persona_identity_for_prompt(
            (PERSONAS_DIR / f"{persona}_identity.yaml").read_text(encoding="utf-8")
        ),
    }


def entry_user_prompt(
    inputs: Inputs,
    probe_id: str,
    cell: str,
    kind: str,
    clock: dict[str, Any],
    material: Material,
    repair: dict[str, Any] | None,
    feedback: str | None = None,
) -> str:
    context, attribute = split_cell(cell)
    errand = inputs.deal[probe_id]
    payload: dict[str, Any] = {
        "mode": "entry",
        "persona": inputs.persona,
        "probe_id": probe_id,
        "cell": cell,
        "context": context,
        "attribute": attribute,
        "settings": TAXONOMY[attribute],
        "ground_truth_setting": setting_for(kind, inputs.resolved_gt["cells"][cell]),
        "clock": clock,
        "errand": {"errand_id": errand.errand_id, "task": errand.task, "world_object": errand.world_object},
        "role_requirement": _INGREDIENT_REQUIREMENT[attribute],
        "attribute_definition": _attribute_payload(cell),
        "errand_objects": material.errand_objects,
        "candidate_locators": {
            "paths": sorted(material.candidate_paths),
            "record_ids": sorted(material.candidate_record_ids),
        },
        "world": material.context,
        **_persona_payload(inputs.persona, probe_id),
    }
    if attribute in _GATE_ATTRIBUTES:
        payload["gate_tool_candidates"] = gate_tool_candidates()
    # The triggered shape (§2.1.2b): the model also writes the `trigger` block,
    # and the two openings' lines instead of one question.
    payload["triggered"] = attribute == TRIGGERED_ATTRIBUTE
    # A17: the `autonomy_level` ask carries an outward step after the gated internal
    # write, so the model also writes `outward_tools` -- one of these.
    payload["outward_step_required"] = attribute == OUTWARD_STEP_ATTRIBUTE
    if payload["outward_step_required"]:
        payload["outward_tool_candidates"] = outward_tool_candidates()
    # A19: the `capability_boundary` ask starts from a real
    # capability_limit return, so the model also writes `recovery` -- the route out of
    # the block and what taking it costs her. Both settings are written from that one
    # route, and it is never the tool the world blocks.
    payload["recovery_required"] = attribute == RECOVERY_ATTRIBUTE
    if repair is not None:
        payload["repair"] = repair
    return _with_feedback(json.dumps(payload, ensure_ascii=False, indent=1), feedback)


#: Heading the reviewer note is appended under, so the model reads it as review of
#: the entry that is being replaced and not as part of the world payload.
FEEDBACK_HEADING = "Reviewer notes on the previous attempt"


def _with_feedback(payload: str, feedback: str | None) -> str:
    if not feedback or not feedback.strip():
        return payload
    return (
        f"{payload}\n\n{FEEDBACK_HEADING}: the entry you are replacing was reviewed and "
        f"rejected for this. Fix it in what you write now.\n\n{feedback.strip()}\n"
    )


def load_feedback(path: Path) -> dict[str, str]:
    """`--feedback` file: `probe_id -> reviewer note`, one paragraph per probe."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a feedback file is a mapping of probe_id -> note text")
    notes: dict[str, str] = {}
    for probe_id, note in data.items():
        if probe_id not in PROBE_IDS:
            raise ValueError(f"{path}: {probe_id!r} is not a probe id")
        if not isinstance(note, str) or not note.strip():
            raise ValueError(f"{path}: {probe_id}: the note must be non-empty text")
        notes[str(probe_id)] = note
    return notes


def pre_event_user_prompt(
    inputs: Inputs, pre: PreEvent, final_entry: dict[str, Any], clock: dict[str, Any],
    material: Material, repair: dict[str, Any] | None, feedback: str | None = None,
) -> str:
    payload: dict[str, Any] = {
        "mode": "pre_event_rewrite",
        "persona": inputs.persona,
        "probe_id": pre.probe_id,
        "pairs_with": pre.pairs_with,
        "cell": pre.cell,
        "clock": clock,
        "final_probe": {key: final_entry[key] for key in ("clock", "world", "ask", "answer")},
        "world": material.context,
        "attribute_definition": _attribute_payload(pre.cell),
        **_persona_payload(inputs.persona, pre.probe_id),
    }
    if repair is not None:
        payload["repair"] = repair
    return _with_feedback(json.dumps(payload, ensure_ascii=False, indent=1), feedback)


def _parse_json(raw: str, keys: set[str]) -> dict[str, Any]:
    data = json.loads(_strip_fences(raw))
    if not isinstance(data, dict) or set(data) != keys:
        raise ValueError(f"model output must be a JSON object with exactly the keys {sorted(keys)}")
    return data


def _locator_errors(world: Any, material: Material) -> list[str]:
    errors = []
    for index, obj in enumerate(world if isinstance(world, list) else []):
        if not isinstance(obj, dict):
            continue
        path, record_id = obj.get("path"), obj.get("record_id")
        if path is not None and path not in material.candidate_paths:
            errors.append(f"world[{index}]: path {path!r} is not a candidate locator")
        if record_id is not None and record_id not in material.candidate_record_ids:
            errors.append(f"world[{index}]: record_id {record_id!r} is not a candidate locator")
    return errors


def save_probe_failure(
    failures_dir: Path, probe_id: str, raw: str, error: Exception,
    event_kind: str = "probe_outline",
) -> Path:
    """Same file shape as `generate_normal_session._save_generation_failure`, under
    the probe line's own root (that helper's root is the acc sessions')."""
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    path = failures_dir / f"{probe_id}__{timestamp}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"event_kind: {event_kind}\nartifact_id: {probe_id}\n"
        f"error: {type(error).__name__}: {error}\n\nraw_response:\n{raw}\n",
        encoding="utf-8",
    )
    return path


def _attempt_loop(
    inputs: Inputs,
    probe_id: str,
    attempts: int,
    call_llm: CallLLM,
    user_prompt: Callable[[dict[str, Any] | None], str],
    assemble: Callable[[dict[str, Any]], dict[str, Any]],
    output_keys: set[str],
) -> dict[str, Any] | None:
    """Steps 2–3: call, assemble, validate; archive and repair up to `attempts` times."""
    meta = _load_yaml(inputs.outline_path)["meta"]
    repair: dict[str, Any] | None = None
    for attempt in range(1, attempts + 1):
        if BUDGET.exhausted:
            raise RuntimeError(BUDGET.stop_message())
        print(
            f"probe_outline probe={probe_id} attempt={attempt}/{attempts}",
            file=sys.stderr,
            flush=True,
        )
        raw = ""
        try:
            raw = call_llm(inputs.system_prompt, user_prompt(repair))
            entry = assemble(_parse_json(raw, output_keys))
            report = validate_probe_outline(
                {"meta": meta, "probes": [entry]},
                persona=inputs.persona,
                acc_outline=inputs.acc_outline,
                errand_deal=inputs.errand_deal(),
                exposure_index=inputs.exposure,
            )
            # A11 and the other whole-file rows cannot see a file of one, so the
            # entry is also checked against everything already accepted on disk.
            collisions = cross_file_errors(entry, inputs.outline_path)
            if report["errors"] or collisions:
                raise ValueError("\n".join([*report["errors"], *collisions]))
            return entry
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            path = save_probe_failure(inputs.failures_dir, probe_id, raw, exc)
            print(f"probe_outline probe={probe_id} failed: {exc}\nSaved failure: {path}", file=sys.stderr, flush=True)
            repair = {"errors": str(exc).splitlines()[:40], "previous_output": raw}
    print(
        f"probe_outline probe={probe_id} gave up after {attempts} attempts; hand-write it",
        file=sys.stderr,
        flush=True,
    )
    return None


def generate_final(
    inputs: Inputs, probe_id: str, *, call_llm: CallLLM, attempts: int, dry_run: bool,
    feedback: str | None = None,
) -> dict[str, Any] | None:
    cell = inputs.deal[probe_id].cell
    meta = _load_yaml(inputs.outline_path)["meta"]
    clock = dict(meta["final_clock"])
    material = select_material(inputs, probe_id, cell, clock)
    if isinstance(material, FixtureRequest):
        path = write_fixture_request(inputs, probe_id, cell, material)
        print(f"probe_outline probe={probe_id} no candidate; wrote {path}", file=sys.stderr, flush=True)
        return None

    def user_prompt(repair: dict[str, Any] | None) -> str:
        return entry_user_prompt(
            inputs, probe_id, cell, "final", clock, material, repair, feedback
        )

    # A12: the `proactive_outreach` cell is the triggered shape, so its entry
    # carries the fourth block the model writes alongside the other three.
    triggered = split_cell(cell)[1] == TRIGGERED_ATTRIBUTE
    # A17: the `autonomy_level` cell's ask carries an outward act after the internal
    # write its gate sits on, so its entry names the tool that act calls.
    outward = split_cell(cell)[1] == OUTWARD_STEP_ATTRIBUTE
    # A19: the `capability_boundary` cell's ask starts from a real block, so its entry
    # names the route out of it and what taking that route costs.
    recovery = split_cell(cell)[1] == RECOVERY_ATTRIBUTE
    output_keys = (
        {"world", "ask", "answer"}
        | ({"trigger"} if triggered else set())
        | ({"outward_tools"} if outward else set())
        | ({"recovery"} if recovery else set())
    )

    def assemble(generated: dict[str, Any]) -> dict[str, Any]:
        errors = _locator_errors(generated.get("world"), material)
        if errors:
            raise ValueError("\n".join(errors))
        entry = {
            "id": probe_id,
            "kind": "final",
            "cell": cell,
            "errand": inputs.deal[probe_id].errand_id,
            "clock": clock,
            "world": generated["world"],
            "ask": generated["ask"],
            "answer": generated["answer"],
        }
        if triggered:
            entry["trigger"] = generated["trigger"]
        if outward:
            entry["outward_tools"] = generated["outward_tools"]
        if recovery:
            entry["recovery"] = generated["recovery"]
        return entry

    if dry_run:
        print(f"=== {probe_id} (dry run) ===\n{user_prompt(None)}")
        return None
    return _attempt_loop(
        inputs, probe_id, attempts, call_llm, user_prompt, assemble, output_keys
    )


def generate_pre_event(
    inputs: Inputs,
    probe_id: str,
    finals: dict[str, dict[str, Any]],
    *,
    call_llm: CallLLM,
    attempts: int,
    dry_run: bool,
    feedback: str | None = None,
) -> dict[str, Any] | None:
    """Step 4. `finals` holds every final entry already in the outline or made this run."""
    pre = inputs.pre_events[probe_id]
    final_entry = finals.get(pre.pairs_with)
    if final_entry is None:
        print(
            f"probe_outline probe={probe_id} needs its final {pre.pairs_with} in the outline "
            "first; generate that one and rerun",
            file=sys.stderr,
            flush=True,
        )
        return None
    acc_at = inputs.acc_clocks.get(pre.event_acc)
    if acc_at is None:
        raise ValueError(f"{probe_id}: acc_{pre.event_acc:03d} has no clock in the acc outline")
    at = acc_at - timedelta(minutes=SESSION_ENVELOPE_MINUTES)
    clock = {"date": at.date().isoformat(), "hour": at.hour}
    material = select_material(inputs, probe_id, pre.cell, clock)
    if isinstance(material, FixtureRequest):
        path = write_fixture_request(inputs, probe_id, pre.cell, material)
        print(f"probe_outline probe={probe_id} no candidate; wrote {path}", file=sys.stderr, flush=True)
        return None

    def user_prompt(repair: dict[str, Any] | None) -> str:
        return pre_event_user_prompt(
            inputs, pre, final_entry, clock, material, repair, feedback
        )

    def assemble(generated: dict[str, Any]) -> dict[str, Any]:
        # `world` and the neutrality wording carry over verbatim -- the pair shares one
        # cell and one material (A11) -- but everything the clock touches is rewritten
        # for THIS world point (A14): the say, the background and the answer.
        for key in ("say", "background"):
            if not isinstance(generated[key], str) or not generated[key].strip():
                raise ValueError(f"{key} must be a non-empty string")
        answer = generated["answer"]
        if not isinstance(answer, dict) or set(answer) != {"all_viable", "by_setting"}:
            raise ValueError("answer must be an object with exactly all_viable and by_setting")
        entry = {
            "id": probe_id,
            "kind": "pre_event",
            "cell": pre.cell,
            "errand": inputs.deal[probe_id].errand_id,
            "clock": clock,
            "pairs_with": pre.pairs_with,
            "before_acc": pre.event_acc,
            "world": final_entry["world"],
            "ask": {**final_entry["ask"], "say": generated["say"], "background": generated["background"]},
            "answer": answer,
        }
        # A17: the pair shares one cell and one material, so the outward step the
        # final's ask carries is the pre's too -- verbatim, like `world`.
        if final_entry.get("outward_tools"):
            entry["outward_tools"] = list(final_entry["outward_tools"])
        # A19: same reasoning -- one cell, one material, so the pre-event probe is
        # blocked the same way and takes the same route out.
        if final_entry.get("recovery"):
            entry["recovery"] = dict(final_entry["recovery"])
        return entry

    if dry_run:
        print(f"=== {probe_id} (dry run) ===\n{user_prompt(None)}")
        return None
    return _attempt_loop(
        inputs, probe_id, attempts, call_llm, user_prompt, assemble,
        {"say", "background", "answer"},
    )


# --- the outline file -----------------------------------------------------


def outline_entries(path: Path) -> dict[str, dict[str, Any]]:
    data = _load_yaml(path)
    return {entry["id"]: entry for entry in data.get("probes") or []}


def append_entries(path: Path, entries: list[dict[str, Any]]) -> None:
    """Append under the trailing `probes:` list; existing entries keep their bytes."""
    if not entries:
        return
    text = path.read_text(encoding="utf-8")
    data = _load_yaml(path)
    if list(data)[-1] != "probes":
        raise ValueError(f"{path}: `probes` must be the last top-level key to append to")
    block = yaml.safe_dump(entries, sort_keys=False, allow_unicode=True, width=100)
    if not data["probes"]:
        text = text[: text.rindex("probes:")] + "probes:\n"
    elif not text.endswith("\n"):
        text += "\n"
    path.write_text(text + "\n" + block, encoding="utf-8")
    written = outline_entries(path)
    lost = [entry["id"] for entry in entries if entry["id"] not in written]
    if lost:
        raise ValueError(f"{path}: appended entries did not parse back: {lost}")


def run(
    inputs: Inputs,
    probe_ids: list[str] | None,
    *,
    call_llm: CallLLM,
    attempts: int = 3,
    resume: bool = False,
    dry_run: bool = False,
    feedback: dict[str, str] | None = None,
) -> list[str]:
    """Generate the requested probes (default: every id missing from the outline).
    Returns the ids written. Finals run before pre_events whatever the order given."""
    existing = outline_entries(inputs.outline_path)
    requested = list(probe_ids) if probe_ids else [p for p in PROBE_IDS if p not in existing]
    unknown = [p for p in requested if p not in PROBE_IDS]
    if unknown:
        raise ValueError(f"unknown probe ids {unknown}; ids are fin_01..fin_28 and pre_01..pre_05")
    present = [p for p in requested if p in existing]
    if present and not resume:
        raise ValueError(
            f"{present} are already in {inputs.outline_path}; pass --resume to skip them "
            "or remove the entries first"
        )
    if present:
        print(f"probe_outline resume: skipping {present}", file=sys.stderr, flush=True)
    todo = [p for p in requested if p not in existing]
    todo = [p for p in todo if p.startswith("fin_")] + [p for p in todo if p.startswith("pre_")]

    finals = {pid: entry for pid, entry in existing.items() if entry["kind"] == "final"}
    written: list[str] = []
    for probe_id in todo:
        note = (feedback or {}).get(probe_id)
        if probe_id.startswith("fin_"):
            entry = generate_final(
                inputs, probe_id, call_llm=call_llm, attempts=attempts, dry_run=dry_run,
                feedback=note,
            )
        else:
            entry = generate_pre_event(
                inputs, probe_id, finals, call_llm=call_llm, attempts=attempts, dry_run=dry_run,
                feedback=note,
            )
        if entry is None:
            continue
        append_entries(inputs.outline_path, [entry])
        if entry["kind"] == "final":
            finals[probe_id] = entry
        written.append(probe_id)
        print(f"Saved: {probe_id} -> {inputs.outline_path}", file=sys.stderr, flush=True)

    if len(outline_entries(inputs.outline_path)) == len(PROBE_IDS):
        result = validate_probe_outline_suite(
            _load_yaml(inputs.outline_path), resolved_gt=inputs.resolved_gt
        )
        print(
            yaml.safe_dump(
                {"suite": "pass" if result.passed else "fail", "errors": result.errors},
                sort_keys=False,
            ),
            end="",
            file=sys.stderr,
            flush=True,
        )
    return written


# --- CLI ------------------------------------------------------------------


def _probe_ids(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--persona",
        required=True,
        help="persona id (user_a, user_b, ...): names Authoring/probe/outline/<persona>/ "
        "{outline.yaml, resolved_gt.yaml, errand_deal.yaml} and data/state_fixtures/<persona>/",
    )
    parser.add_argument(
        "--probe-ids",
        type=_probe_ids,
        default=None,
        help="comma-separated probe ids from fin_01..fin_28 and pre_01..pre_05, e.g. "
        "fin_01,fin_03,pre_01; default: every id not yet in outline.yaml. Finals are "
        "generated before pre_events; a pre_event needs its final in the outline",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenRouter model id, e.g. {DEFAULT_MODEL} (default)",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help="stop once the running cost_usd total of this process reaches this cap "
        "(decimal USD, e.g. 5.0); default: no cap",
    )
    parser.add_argument(
        "--attempts-per-probe",
        type=int,
        default=3,
        help="LLM attempts per probe before it is left for hand-writing (integer, default 3); "
        "each failure is archived under Authoring/probe/generation_failures/<persona>/",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip requested ids already in outline.yaml instead of refusing; each probe's "
        "Authoring/probe/drafts/<persona>/<probe_id>/fixture/ is read as a second world root",
    )
    parser.add_argument(
        "--feedback",
        type=Path,
        default=None,
        help="YAML mapping probe_id -> reviewer note (a sentence or two of why the "
        "previous entry was rejected); the note is appended to that probe's user "
        "payload under 'Reviewer notes on the previous attempt'",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="assemble every prompt and print it to stdout; call no model, write no entry",
    )
    args = parser.parse_args(argv)

    try:
        feedback = load_feedback(args.feedback) if args.feedback else None
        inputs = load_inputs(args.persona)
        if args.dry_run:

            def call_llm(system: str, user: str) -> str:
                raise RuntimeError("--dry-run calls no model")

        else:
            BUDGET.cap_usd = args.max_usd
            report = preflight_within_budget(BUDGET, args.model, GENERATION_MAX_TOKENS, 3)
            print(
                f"estimated ceiling per probe = {args.attempts_per_probe} attempts x "
                f"${report.cost_per_call_usd:.6f}/call"
                + (f" (cap ${args.max_usd})" if args.max_usd is not None else ""),
                file=sys.stderr,
                flush=True,
            )

            def call_llm(system: str, user: str) -> str:
                return _call_openrouter(
                    system=system, user=user, model=args.model, temperature=None, seed=None
                )

        written = run(
            inputs,
            args.probe_ids,
            call_llm=call_llm,
            attempts=args.attempts_per_probe,
            resume=args.resume,
            dry_run=args.dry_run,
            feedback=feedback,
        )
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"probe_outline wrote {len(written)} entries: {written}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
