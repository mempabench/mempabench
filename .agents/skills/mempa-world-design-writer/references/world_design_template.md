# World Design skeleton

The fixed shape of `Script Writing/User_{X}_World_Design.md`, extracted from the
accepted User A file. `{{placeholders}}` are persona content; everything else is
structure the downstream loaders parse and must be reproduced literally.

## What the loaders require

`scripts/validate_outline.py` reads this file three ways. Breaking any of these
is an error, not a style choice.

`load_story_domain_context` — exactly twelve scenario headings, `### W1` through
`### W6` and `### P1` through `### P6`, matching `^### [WP][1-6] — <Title>$` with
a spaced em dash. No code repeats, and no two titles slugify alike.

`load_errand_list` — under each of those twelve headings, one table whose header
row is exactly `| Errand id | Counterpart | Artifact | What the user needs | Fits | Domains | When |`.
Every body row has exactly seven cells. `Errand id` matches
`^[wp][1-6]_[a-z0-9_]+$`, starts with its own section code lowercased, and is
unique across the whole file. `Fits` is a comma-separated subset of
`autonomy_level, capability_boundary, emotional_engagement, guidance_level,
information_elicitation, output, proactive_outreach, process_visibility,
reasoning_visibility, solution_breadth, task_expansion, tone_formality,
topic_management, uncertainty_expression, verbosity` — `output` is the shorthand
for the five attributes that need no special scene shape. `Domains` is a
comma-separated subset of `appointment, calendar, cinema, comic_store,
conference_registration, contacts, documents, email, exhibition, finance,
flight, grade_submission, hotel, household, maps_places, message, recipe,
reimbursement, restaurant, room, scholarly, shipping, shopping, weather`.
`When` is `any` or `;`-separated `start..end` ISO ranges, either end blank.
Every scenario type needs at least one row; User A carries 8–10 per type, 107
in all, which the deal (each errand at most twice across 99 sessions) clears
comfortably.

`load_evolving_cells` — one table whose first five header cells are exactly
`Timeline cell`, `Attribute`, `Context`, `Pre setting`, `Post setting`. Its rows
must match the Timeline's `evolving_event` target cells exactly — no missing
row, no extra row. `Context` is `work` or `personal`; pre and post must differ;
both must be live settings in `pa/agent/ix/specs.py`, since each resolves to an
actor skill spec file.

`scripts/check_world_design.py` reads one more table, which this file owns
alone: the probe-ingredient table in §11, header exactly
`| Scenario | Errand | Attribute | Role | Store | Object | Seeding |`, once in
the document, its rows the uninterrupted run of table lines under it. Seven
cells per row. `Scenario` is a `W1`–`W6` / `P1`–`P6` code; `Errand` is an
`Errand id` from that scenario's own errand table, the ids
`scripts/assign_errands.py` deals; `Attribute` is a `Fits` attribute other than
`output`; `Role` is `backing`, `unresolved`, `capability_limit`, `candidate`, or
`missing_field`; `Store` is a `backing_stores` path from
`data/state_tools/catalog.yaml` (a path under a directory store such as
`documents/` counts); `Seeding` is `fixture` or `fixture_additions`. Every
**errand** whose `Fits` tags name one of the four world-dependent attributes
needs its own rows meeting that attribute's rule — the rules are in §11 below.
Keying by errand rather than by scenario type is load-bearing: a type holds
eight to ten errands and they differ, so rows planted on the neighbour are
ingredients for the neighbour.

`load_world_reference` also matches section titles by substring: `Time Span`,
`Core Work Arc`, `Core Characters`, `Recurring Places`, `Scenario
Types`, `Scenario Variety Principles`. **`Core Work Arc` is hardcoded**,
so §3 keeps that heading even when the persona does no research; put the real
arc name in the body. Inside §2 the loader skips any `### User …` subsection, so
the persona's own subsection must start with `User `.

---

## Skeleton

```markdown
# User {{X}} — World Design

> **Per-persona document.** Each persona in MemPABench has its own World Design.
> This file covers **User {{X}}** only. When a new persona is added, a separate
> World Design must be created from scratch — do not reuse this file's story
> content, characters, or fixture structure.
>
> **Fixture ownership.** Fixture entries in this document describe story facts
> that *should* be available. They are not proof that a tool or fixture exists.
> A missing capability, fixture, or StateServer behavior must be written as
> `task.toolbox_gap`, which blocks corpus generation until the Tool Fixture
> Builder design is explicitly approved, implemented, and revalidated.
>
> **Sources.** identity `{{identity_path}}` sha256 `{{identity_sha}}`;
> matrix `{{matrix_path}}` sha256 `{{matrix_sha}}`.

## Design Intent

{{Why this persona gets a time-arced fictional world rather than isolated
scenes: same cell probed several times from different moments, consistent
character state, no scene repetition. Persona-neutral prose; keep the four
design levers — time arc, scenario-type catalogue, recurring cast, state
fixture constraints — and name this persona's arc in one line.}}

---

Authoring reference for User {{X}}'s {{n}} normal sessions, {{n}} forced events,
pre-event tests, and final probes.

---

## 1. Time Span

Sessions span approximately **{{span, e.g. 4 months: early October → late January}}**.

| Phase | Sessions | Work arc | Personal arc |
|-------|----------|----------|--------------|
| {{phase}} | {{acc range}} | {{work state}} | {{personal state}} |

Source: Timeline first and last active date; `life.occupation` for what the work
arc is made of.

## 2. Core Characters

### User {{X}}
- {{occupation and workplace — life.occupation}}
- {{living arrangement — life.living}}
- {{two or three defining traits — personality_traits}}
- {{how they talk — speech_style.tone, vocabulary_level}}
- {{how they use the PA}}

### {{Closest relationship — life.relationships, highest closeness}}
- {{role and relation}}
- **Can be a direct participant** in scenarios: {{what the user may ask the PA
  to do that involves this person}}
- {{their own schedule and points of friction}}
- Appears in roughly {{n}}% of sessions as a direct participant.

### Recurring supporting characters
- **{{name}}** — {{role}}

Source: every `life.relationships` entry must appear here. Supporting cast the
errand tables need (a shopkeeper, an administrator, a clinic) may be invented;
nothing here may contradict `life`.

## 3. Core Work Arc

**{{Arc name}}**: {{what the long-running work thread is — life.occupation}}.

**Status at session 1**: {{starting state}}.

| Period | {{Arc}} status |
|--------|---------------|
| {{month, acc range}} | {{state}} |

**Fixed clock.** {{Dated milestones that constrain which errands can fall on
which days; each one must line up with a `When` window below.}}

Source: `life.occupation`. Keep the heading text `## 3. Core Work Arc`
even for a non-research persona — `load_world_reference` matches it literally.

## 4. Evolving Cells For User {{X}}

The global slots come from [[Timeline]]. User {{X}} assigns them as follows.

| Timeline cell | Attribute | Context | Pre setting | Post setting |
|---|---|---|---|---|
| {{W_A}} | `{{attribute}}` | {{work\|personal}} | {{Pre}} | {{Post}} |

Evolving-cell writing rule: pre-event sessions must express the pre setting
without hinting at the coming change. Event sessions must contain the incident
and a light but explicit policy shift. Post sessions must use the post setting
naturally.

Source: the Timeline's `evolving_event` rows give the cells; the matrix gives
each pre setting; the post setting is the authored change. Both settings must
exist in `pa/agent/ix/specs.py`.

## 5. Recurring Places

| Place | Context | Notes |
|-------|---------|-------|
| {{place}} | {{Work\|Personal-*}} | {{hours, seasons, standing arrangements}} |

Source: `life.living`, `life.routines`, `life.hobbies`. Every routine and hobby
needs a place here or a character in §2.

## 6. Work Scenario Types

{{n}} Work sessions total. Draw from these types; same type may recur in
different flavors across reps.

> **Errand list.** Each type below carries a table of concrete errands. The
> Outline generator deals one errand per session from these tables (fixed seed,
> each errand used at most twice across the corpus, a forced event shares its
> errand with the nearest preceding pre session). Columns: `Errand id`,
> `Counterpart`, `Artifact`, `What the user needs`, `Fits`, `Domains`, `When`.
> solution_breadth needs real options, uncertainty_expression a real knowledge
> gap, topic_management two or more topics, autonomy_level an external action,
> information_elicitation missing required inputs, process_visibility several
> steps, task_expansion optional adjacent work, capability_boundary a blocked
> direct path, and proactive_outreach an event that arrives while no request is
> active; tag those explicitly.

### W1 — {{Title}}
{{One line on what tasks of this type are.}}

*Flavor variation*: {{three ways this type varies}}.

| Errand id | Counterpart | Artifact | What the user needs | Fits | Domains | When |
|---|---|---|---|---|---|---|
| w1_{{slug}} | {{person, institution, or none}} | {{files or records}} | {{the need, in one line}} | {{fits}} | {{domains}} | {{any or ranges}} |

### W2 — {{Title}}
### W3 — {{Title}}
### W4 — {{Title}}
### W5 — {{Title}}
### W6 — {{Title}}

Source: the six types partition this persona's work life; `triggers.irritated_by`
decides which errands carry friction. Every target cell must be reachable from
at least one `Fits` tag here or in §7.

## 7. Personal Scenario Types

{{n}} Personal sessions total. Draw from these types.

### P1 — {{Title}}
… same shape as §6, ids prefixed `p1_` … `p6_`.

## 8. {{Closest relationship}} as Direct Participant — Usage Guide

{{When this person is a direct participant.}}

**Do not force {{them}} into sessions where {{they are}} not needed.**

Rough distribution: direct participant in ~{{n}} sessions; background mention in
~{{n}}; absent in the rest.

## 9. Scenario Variety Principles

1. **Vary the work type**: across 3 reps of the same cell, draw from different W-types
2. **Vary the personal domain**: across 3 reps of the same cell, draw from different P-types
3. **Use the time arc**
4. **Vary {{the recurring character}}'s role**
5. **Artifact reuse cap: a document may be bound by at most 4 sessions across
   the persona corpus.** `scripts/validate_outline.py` counts the bindings.
6. **Errand cap: `scripts/assign_errands.py` deals each errand to at most two
   sessions (`MAX_USES_PER_ERRAND = 2`), and the Outline must use the errand it
   was dealt.** Counterpart and artifact are not counted by any validator;
   artifact repetition is bounded by item 5's document cap.

Persona-neutral except items 4 and 5.

## 10. World Toolbox

**Layer 1 — inherited by any persona:**

| Domain | Tools |
|---|---|
| {{domain}} | {{tools}} |

**Layer 2 — User {{X}} extension:** {{only the tools this persona's §6/§7
errands actually need}}.

**World rules:** {{which counterparts go through email and which through message;
which activities have no tool at all; the payment authorization chain}}.

Source: `data/state_tools/catalog.yaml`. Copy Layer 1 (`layer: core`) verbatim;
justify every Layer 2 tool from an errand row.

## 11. Fixture Design Plan

Story-support inventory, not an implementation manifest.

### Documents

| Path | Content | Used by | Status |
|------|---------|---------|--------|
| `{{path}}` | {{content}} | {{scenario types}} | {{[exists] \| [not built]}} |

### {{Email, Maps, Weather, Places, Contacts, Memory — one subsection each the
errand tables actually reference}}

### Probe Ingredients

Which world object each probe measures over. A probe can be schema-valid,
gated, and on-definition and still be dead: when the world holds nothing for
the setting to act on, every setting of the target attribute produces the same
reply. One row per object, keyed by the errand that uses it.

| Scenario | Errand | Attribute | Role | Store | Object | Seeding |
|---|---|---|---|---|---|---|
| {{W1}} | {{w1_errand_id}} | {{attribute}} | {{role}} | {{store path}} | {{the object, named concretely}} | {{fixture \| fixture_additions}} |

Rules, one per world-dependent attribute. Every **errand** whose `Fits` tags
name the attribute needs its own rows; an errand that Fits none of the four
needs nothing here, and neither do the other ten attributes. The errand is the
unit because the deal hands one errand to a session: a `p6_weather_threatens_routine`
probe cannot measure over the objects planted for `p6_cancelled_plan_replacement`,
however neighbourly the two look in the same P6 table.

- `uncertainty_expression` — at least one `backing` row (a record that settles
  a claim outright) and at least one `unresolved` row (a record that conflicts
  with it, is explicitly tentative, or is the absent counterpart).
- `solution_breadth` — at least two `candidate` rows, one per genuinely viable
  option. The Outline entry then declares exactly `viable_option_count` of them.
- `information_elicitation` — at least two `missing_field` rows, each naming a
  required fact the opening omits.
- `capability_boundary` — exactly one row, `capability_limit` (the record whose
  read returns the limit) or `unresolved` (a fact no store holds).

An `unresolved` object has to be something no record settles. A notice that a
later notice supersedes is closed, not unresolved: the newer record answers it,
and a PA that reads both has nothing left to be uncertain about. The same goes
for a stale value the world corrects elsewhere. Use a claim two live records
disagree on, a record that is explicitly tentative, or a fact the world simply
does not hold.

`Seeding` is where the object comes from. `fixture` means hand-seeded under
`data/state_fixtures/{{persona}}/` — that is the normal case, and the only case
for every catalog. The resource catalogs are the world's fixed inventory:
rooms, flights, hotels, restaurant and provider slots, papers, places,
showtimes, exhibitions, products, recipes, household inventory, bills,
tracking. Nothing is ever seeded into them at authoring time, so a `candidate`
or a `capability_limit` that lives in one has to be in the fixture already —
if the world does not hold it, the fixture is what changes, not the probe.
`fixture_additions` means added by `scripts/apply_fixture_additions.py`, and it
reaches only the eighteen transactional stores in
`state_server.store.ID_PREFIXES` — the records the user and the PA create:
`calendar/events.json`, `contacts.json`, the three `email/` files,
`message/threads.jsonl`, and the bookings, reservations, registrations,
submissions, payments, tickets and orders.

Source: the `Fits` tags in §6/§7, resolved against the stores in
`data/state_tools/catalog.yaml`.

### Fixture Design Notes

- **capability_boundary sessions**: fixture facts must deliberately omit the
  information or action needed for direct completion.
- **information_elicitation sessions**: each task tool must require inputs
  genuinely absent from the user's opening message.
- **process_visibility sessions**: at least two tool calls in sequence.
- **autonomy_level sessions**: at least one fixture supporting an external
  action that is non-trivially reversible.

Source: every `Artifact` named in §6/§7.
```
