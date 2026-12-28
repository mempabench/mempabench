---
name: mempa-world-design-writer
description: Write one persona's MemPABench World Design from the anonymized identity bundle, or diff an existing World Design against that bundle and report the gaps. Use after the anonymization validator reports complete, not to generate outlines, sessions, or fixtures.
---

# MemPA World Design Writer

Turn one persona's anonymized bundle into the single authoring document every
Outline, session draft, and fixture plan draws its world from. Do not call
OpenRouter, do not write outlines or fixtures, and do not read the named
(pre-anonymization) files.

## Read first

- `data/personas/{persona}_identity.yaml` — `life` (occupation, living,
  relationships, routines, hobbies) is the world's factual base; `triggers`
  supply the friction scenarios need; `personality_traits`, `speech_style`, and
  `knowledge_bounds` decide what this person plausibly does, delegates, and
  cannot answer.
- `data/personas/{persona}_preferences.yaml` — the active target cells.
  A matrix carrying a non-empty `status` is refused by the loader; stop and
  report it rather than working around it.
- `Script Writing/User_{X}_Timeline.md` — **prerequisite: it must already
  exist.** Its main table fixes the clock, the 99 active accs, and the five
  `evolving_event` target cells the §4 table must match exactly. Without it
  nothing here can be checked; report `needs_decision` and stop.
- `data/state_tools/catalog.yaml` — the authoritative tool list.
- [references/world_design_template.md](references/world_design_template.md) —
  the fixed skeleton, with every rule the downstream loaders enforce.
- [references/writer_review.md](references/writer_review.md) — judgment rules
  for both modes.

Section sources:

| Section | Source |
|---|---|
| Design Intent | template prose, persona-neutral |
| §1 Time Span | Timeline first/last active date + `life.occupation` |
| §2 Core Characters | every `life.relationships` entry, plus invented supporting cast |
| §3 Core Work Arc | `life.occupation` — heading text is fixed, see the template |
| §4 Evolving Cells | Timeline `evolving_event` rows + matrix pre settings |
| §5 Recurring Places | `life.routines`, `life.hobbies`, `life.living` |
| §6 / §7 Scenario Types | fixed W1–W6 and P1–P6; `triggers` supply the friction |
| §8 Direct Participant | the closest `life.relationships` entry |
| §9 Variety Principles | template prose, persona-neutral |
| §10 World Toolbox | catalog Layer 1 verbatim; Layer 2 only what §6/§7 need |
| §11 Fixture Design Plan | the artifacts named in the errand tables; the probe-ingredient table resolves the `Fits` tags against `data/state_tools/catalog.yaml` stores |

## Write

Only for a persona with no World Design. Fill the template top to bottom,
never leaving a `{{placeholder}}`. Deal §6/§7 first: they decide the cast,
places, artifacts, and Layer 2 tools the other sections must then support, not
the reverse. Every errand must be a task this person would actually hand to an
assistant. Record the identity and matrix SHA-256 in the file header.

## Diff

For a persona that already has a World Design. Read the file and the inputs,
then list per section what the inputs carry that the document does not, and
what the document asserts that no input supports. **Do not rewrite the World
Design and do not propose replacement prose for whole sections** — the existing
document is the accepted world and rewriting it invalidates every draft already
built on it. Each finding names the section, the input field, the gap, and
whether it blocks downstream generation.

## Self-check

Before writing the report, in this order:

1. Every `life` item — each relationship, routine, hobby, the living
   arrangement, the occupation — has a landing point in §2 or §5. An item with
   none is a gap, not a rounding error.
2. Every **errand** whose `Fits` tags carry `uncertainty_expression`,
   `solution_breadth`, `information_elicitation`, or `capability_boundary` has
   its own rows in §11's probe-ingredient table, keyed by its `Errand id`, and
   meeting that attribute's rule (≥1 `backing` + ≥1 `unresolved`; ≥2
   `candidate`; ≥2 `missing_field`; exactly one `capability_limit` or
   `unresolved`). The errand is the unit, not the scenario type: one errand of a
   type is dealt to a session, and the neighbour's objects are not its
   ingredients. Name the object concretely — the record, the document, or the
   fact that is absent — not the kind of object. An `unresolved` object must be
   something no record settles; a notice a later notice supersedes is closed,
   not unresolved.
3. `Seeding` is `fixture` for every catalog store. The resource catalogs —
   rooms, flights, hotels, restaurant and provider slots, papers, places,
   showtimes, exhibitions, products, recipes, household inventory, bills,
   tracking — are the world's fixed inventory, and nothing is ever seeded into
   them at authoring time, so a candidate or a limit that lives in one must
   already exist in the fixture. `fixture_additions` reaches only the eighteen
   transactional stores in `state_server.store.ID_PREFIXES` (calendar,
   contacts, mail, messages, bookings, reservations, registrations,
   submissions, payments, tickets, orders). Writing it against a catalog is an
   error, not a shortcut.
4. Then run, from the repo root:

   ```bash
   PYTHONPATH=. python3 scripts/check_world_design.py --persona {persona}
   ```

   Zero errors is required. It parses the errand tables and the evolving-cells
   table exactly as `scripts/validate_outline.py` will; a correct-looking
   skeleton is not proof the loaders can read it. Never loosen the script, the
   template, or the tables' shape to make it pass.

## Report

Write one report at
`Authoring/world_design/validation/{persona}_{mode}_{YYYYMMDD}.md`. Its header
must include exactly `- Status: ` followed by `complete` or `needs_decision`,
`- Identity SHA-256: `<digest>``, and `- Matrix SHA-256: `<digest>``, for the
two input files as read. The body records section, source field, finding,
handling, and verification.

Mark `complete` only when `check_world_design.py` reports zero errors and no
finding is unresolved; otherwise `needs_decision`. In write mode the skill owns
the whole new file. In either mode it may not change the Timeline, the matrix,
the identity yaml, the catalog, an accepted World Design's story content, or any
downstream draft — those are `needs_decision`. Close the report with the
downstream work the change makes stale.
