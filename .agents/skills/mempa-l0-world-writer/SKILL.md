---
name: mempa-l0-world-writer
description: Build one persona's L0 world — the canon and the records — from an accepted World Design, by adding records into the containers that already exist. Use for a persona with no fixture yet, not to add tools, stores, or domains.
---

# MemPA L0 World Writer

The tool set is shared by every user and must not grow a parallel copy per
persona. A new persona adds records **into the existing containers** — more
emails into the one email store, more rooms into the one room catalog. Nothing
here adds a tool, a store, or a domain: a capability the catalog lacks **stops
this skill** and opens a `mempa-tool-fixture-builder` design.

Order of work: World Design → canon → records. The canon is written first and
is the single source of truth for every name, date, number, channel and
visibility stamp the records then carry.

Do not call OpenRouter, do not write Outlines or session drafts, and do not read
the named (pre-anonymization) files.

## Read first

- The accepted World Design,
  `{OBSIDIAN_BASE}/Script Writing/User_{X}_World_Design.md`. §2 (cast and
  channels), §3 (the work arc), §5 (recurring places), §9 (variety), §10 (the
  toolbox this world is allowed to use), §11 (documents, per-store subsections,
  and the **Probe Ingredients** table — `Scenario | Attribute | Role | Store |
  Object | Seeding`). §11's rows are the fixture contract; §6/§7 errand rows are
  what they serve.
- The accepted Outline, `Authoring/outline/drafts/{persona}/outline.yaml`, for
  per-session dates. **If no Outline exists yet**, build the static world now —
  canon, cast, places, catalogs, documents, world-scope calendar — **plus every
  record the design already fixes verbatim** (store, id and content written
  down, dated by the Timeline). A record whose existence or content the Outline
  decides waits: the design lists those as deferred and the report says so. A
  probe that needs a not-yet-existing record declares it under
  `probe.fixture_additions` (transactional stores only, per `ID_PREFIXES`) — it
  never cites an id that does not exist; `scripts/apply_fixture_additions.py`
  materialises the additions once the Outline lands, the deferred pass fills the
  rest, and `scripts/validate_self_view.py` is rerun in the same commit.
- `data/state_tools/catalog.yaml` — the authoritative tool list and, through
  `backing_stores`, the authoritative store list. Read-only here.
- **Every existing persona's `data/state_fixtures/<p>/`** — the reuse inventory.
  This is not optional: it is how the world stays one world.
- `data/anonymizer/out/{persona}/record.yaml` — the `substitutions` list. Every
  `from` value is a source-world name that must appear nowhere in the canon, the
  records, or the design; every `to` value is the name to use.
- [../mempa-tool-fixture-builder/references/reuse_rules.md](../mempa-tool-fixture-builder/references/reuse_rules.md)
  — world-public vs persona-private, the `persona:` tag rule, the four-way
  classification, and why catalogs are fixed inventory.
- [references/canon_template.md](references/canon_template.md) — the canon skeleton.
- `state_server/store.py` — `ID_PREFIXES` (the eighteen transactional stores)
  and `_date_visible`; `scripts/validate_l0_world.py::ARRIVAL_FIELDS` is the
  per-store stamp table read off those call sites.

## Phase 1 — Inventory

Before designing anything, walk every §5 place, every §2 person, and every §11
ingredient row, and ask three questions in order: does a record already exist in
**any** persona's fixture that is world-public and reusable as-is; does the
container exist; is a tool missing. Classify each with the Builder's four
categories.

| Need | WD ref | Store | Container exists | Reusable record | Class | Action |
|---|---|---|---|---|---|---|

`Class` is one of `reusable capability`, `missing capability`,
`fixture/argument problem`, `new business domain`. `Reusable record` names the
persona and the id, or `none`. Persona-private stores never yield a reusable
record — say `n/a (private)` and move on.

A `missing capability` or `new business domain` row ends the inventory for that
need. Do not design around it, do not pick the nearest tool that half fits.

## Phase 2 — Design

Write `Authoring/l0_world/designs/{persona}_{YYYYMMDD}/design.md`, modelled on
`Authoring/tool_fixture/designs/user_a_l0_rebuild_20260902/design.md`:

1. **Canon draft** — the whole `world_canon_L0.md` as it will be written,
   inline. Names, addresses, hours, prices, weekday facts, must-exist facts,
   must-NOT rules.
2. **Per-record table**, one row per record to be written:

   | Id | Store | Scope | Date of existence | Serves | Source |
   |---|---|---|---|---|---|

   `Scope` is `world` or `persona`. `Date of existence` is the visibility stamp
   and the field it goes in (`date`, `visible_from`, `created_date`,
   `published_date`, `issued_date`, `placed_at`) — the day the record came into
   existence, never the day it is about. `Serves` is an acc number or a §6/§7
   scenario type. `Source` is `reused from <persona>` or `new`.
3. **Builder handoffs** — every `missing capability` and `new business domain`
   row from Phase 1, with the World Design line that asks for it. The design
   stops there for those items; it does not propose the tool.
4. **Decisions** — anything the World Design leaves open that the records fix
   (a home airport, an opening hour, a price), each with the alternatives.

**Then stop for owner approval.** Nothing under `data/`, `scripts/`, or
`Authoring/outline/` is touched in Phase 1 or 2.

## Phase 3 — Implement

Only an approved design.

1. Write `data/state_fixtures/{persona}/authoring/world_canon_L0.md` first.
   It must carry a `## Self-view ownership` block naming every store the
   self_view extractor reads — today `documents/**`, `my_desktop/**` and
   `scholarly/papers.json` — as either `- own: <store>` (the person's own
   things, extracted) or `- background: <store>` (world furniture, such as a
   paper catalog reused from another persona: one `kind: pa_only` entry per
   object, no LLM call). An undeclared store is a hard error
   (`self_view_ownership_undeclared`); there is no default and no exemption
   list, so a new store or a new persona means a new line in that canon.
   `authoring/self_view.yaml` records the canon it was extracted from
   (`extracted_from.canon_sha256`); that record is not checked. After any
   later edit to the canon, rerun
   `scripts/extract_self_view.py --persona {persona}` in the same commit when
   an object's self-view content changed; then
   `python scripts/validate_self_view.py --persona {persona}` must pass. A
   self_view whose content no longer matches the world (`self_view_stale`) is
   refused when it is loaded.
   A persona with no `self_view.yaml` yet needs
   the extraction before its Outline validation, which reviews it first.
   A fact the person knows by heart that lives in no document — their own
   saved delivery-address id, say, which is a session's gate — goes in as a
   hand-written `kind: record` entry (object = the fixture file holding it,
   `recall_exactly` = the verbatim value); the extractor carries such
   entries over on every rewrite.
2. Add the records to the **existing** stores under
   `data/state_fixtures/{persona}/`. Ids follow the store's own scheme
   (`ID_PREFIXES` where it has one; the catalog's existing shape otherwise —
   `A101`, `rest_siam_garden`, `GLX718294`). A reused world-public record is
   **copied** into this persona's tree, keeping its id: fixtures are per-persona
   directories that the harness copies wholesale, so there is no shared path.
3. Never edit `data/state_tools/catalog.yaml`, a tool handler, or another
   persona's fixture.
4. Then, from the repo root:

```bash
PYTHONPATH=. python3 scripts/validate_l0_world.py \
    --root data/state_fixtures/{persona} --persona {persona}
PYTHONPATH=. python3 scripts/check_world_design.py --persona {persona}
```

`--persona` alone is not enough: `--root` defaults to
`data/state_fixtures/user_a`, and `--persona` defaults to the `--root` directory
name, so passing only `--persona` validates User A's fixture against this
persona's Outline. Pass `--root`. Add `--outline
Authoring/outline/drafts/{persona}/outline.yaml` once an Outline exists — that
is the default the persona implies, and it is what runs the Probe Ingredients
sweep; without an Outline the sweep is silently empty and the run proves less
than it looks.

Zero errors is required from both. Never loosen a script, a floor, or a check to
make a world pass — a floor that this persona genuinely cannot meet is a
`needs_decision`, not an edit.

## What this skill may not do

- **Add a tool, a store, or a domain.** A `missing capability` or
  `new business domain` classification stops the writer and opens a Builder
  design. Do not route the need through the nearest tool that half fits.
- **Edit `catalog.yaml`** — including promoting `layer: persona:<id>` to
  `layer: core` when this persona needs another persona's Layer 2 tool. That is
  the correct outcome (see `reuse_rules.md`), and it is a Builder edit. List it
  as a handoff.
- **Write into a resource catalog through `fixture_additions`.** Only the
  eighteen transactional stores in `ID_PREFIXES` accept the patcher; a
  `candidate` or `capability_limit` in a catalog must be hand-seeded here,
  before any session runs.
- **Edit another persona's fixture** — with one exception: promoting a record
  that persona holds as persona-scoped to `scope: "world"`, when this World
  Design needs the same public fact. Record the promotion in **both** designs —
  a row in this design's per-record table with `Source: reused from <persona>`
  and a `scope: persona → world` note, and a line in that persona's canon
  under *Clock and alignment notes* — then rerun that persona's
  `validate_l0_world.py`. A promotion that changes a value rather than a scope
  is not a promotion; it is a contradiction, and it is `needs_decision`.
- **Change the World Design, the Timeline, the matrix, or the Outline.** All
  `needs_decision`.

## Report

Write `Authoring/l0_world/validation/{persona}_{YYYYMMDD}.md`. Its header must
include exactly `- Status: ` followed by `complete` or `needs_decision`,
`- World Design SHA-256: `<digest>``, and `- Canon SHA-256: `<digest>``, for the
files as read and as written.

The body records: the Phase 1 inventory table as run; per store, records added
and how many were reused vs new; every decision from design §4 and how it was
settled; the two commands' output verbatim; and every deferred item (the
session-dated records waiting for an Outline, each Builder handoff).

Mark `complete` only when both scripts report zero errors, no Builder handoff is
outstanding, and no record is deferred. Otherwise `needs_decision`.

Close by naming what comes next: the Outline for this persona if it does not
exist yet, and — after the complete corpus has passed
`validate_event_corpus.py` — `.agents/skills/mempa-tool-fixture-validator`,
which independently reviews catalog, fixtures and StateServer execution and
reports under `Authoring/tool_fixture/validation/`. This skill does not approve
its own world.
