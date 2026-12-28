# Reuse rules for the shared world

One tool set, one catalog, many personas. A new persona does not get a world of
its own: it adds records **into the containers that already exist**. A store or
a tool is added only when a World Design needs a capability the catalog lacks,
and what is added is then public — every persona may use it.

Read by `mempa-tool-fixture-builder` (design phase) and by
`mempa-l0-world-writer` (Phase 1 inventory). Neither invents a capability.

## Fixtures are per-persona directories, and reuse means copy

`harness/state_runtime.py` builds a run with
`shutil.copytree(fixture_root / user_id, state_root)`, where `fixture_root` is
`data/state_fixtures/`. The whole persona directory is copied; nothing is read
from a sibling persona and there is no shared path. So **a reused record is
copied into the new persona's own tree**, not referenced. Reuse buys the
content — the name, the address, the hours, the schema shape — never a link. The
two copies then drift independently, which is correct: only the design document
says they started as one record.

## World-public vs persona-private

**World-public** — the shared physical and published world. Reusable as-is
across personas unless the World Design contradicts a field:

- `places/nearby.json`, `maps/route_options.json`, `weather/forecasts.json`
- `restaurant/slots.json`, `appointment/availability.json`, `room/rooms.json`
- `flight/flights.json`, `hotel/hotels.json`, `cinema/showtimes.json`,
  `exhibition/exhibitions.json`
- `scholarly/papers.json`, `recipe/recipes.json`, `shopping/products.json`,
  `comic_store/items.json`
- `calendar/events.json` rows carrying `scope: "world"` (holidays, civic dates)

A restaurant, a clinic, a paper, a flight, a public holiday is one fact about
one world. Two personas in the same city eat at the same restaurants. Copy the
record verbatim, keep the id, and record the source in the design.

Contradiction is the only bar. If the new persona's World Design puts the
clinic on different hours, or gives the exhibition different dates, the record
is **new**, not reused — and the design says which persona's world is now
wrong, because a shared fact cannot hold two values by accident.

**Persona-private** — one person's life. Never shared, never copied, no matter
how convenient the shape looks:

- `email/inbox.jsonl`, `email/drafts.jsonl`, `email/sent.jsonl`
- `message/threads.jsonl`, `contacts.json`
- `calendar/events.json` rows with `scope: "personal"`
- `documents/`, `my_desktop/`
- every booking, reservation, registration, submission, payment, ticket, order
- `finance/bills.json`, `finance/payment_methods.json`, `household/inventory.json`,
  `shipping/tracking.json`, `shipping/addresses.json`

These are addressed to a person. Copying one imports another persona's cast and
another persona's Outline. Write them fresh from the World Design.

## How the `persona:` tag in `catalog.yaml` is read

Every tool carries `layer: core` or `layer: persona:<id>` (today: 67 core, 2
`persona:user_a` — the two exhibition tools).
No code reads the field; `harness/state_runtime.world_toolbox_tools` filters on
`status: implemented` only. The tag is documentation, and it records **who
needed the tool first, not who owns it**. Every implemented tool is available to
every persona at runtime.

**Rule: a second persona that needs the tool promotes it — `layer: persona:user_a`
becomes `layer: core`, and the World Design §10 tables of both personas move it
from Layer 2 to Layer 1.** The alternative (a list of personas) is not chosen:
`layer` is a single scalar in `schema_version: 3`, a list would need a schema
change and a parser that nothing today has, and the fact worth recording — "more
than one persona needs this" — is exactly what `core` already means. The
promotion is a catalog edit, so it goes through the Builder's design phase like
any other; the L0 writer never edits `catalog.yaml`.

## The four-way classification

Every capability a World Design asks for lands in exactly one of these. The
first two are the Builder's normal work; the third is usually the writer's; the
fourth stops everything.

| Class | Test | Example |
|---|---|---|
| **reusable capability** | A catalog tool already reaches the need, and a container exists for the record | User B's private dining room and self-tape room are `room_booking_search` over `room/rooms.json` — the same tool User A books seminar rooms with. Nothing is added; rows are seeded. |
| **missing capability** | The domain exists but no tool performs the verb | An exhibition timed-entry slot cannot be searched: `exhibition_ticket_purchase` takes venue/exhibit/date/quantity and no entry time (User A design §G.1). Wanting to search slots is a new tool in an existing domain. |
| **fixture/argument problem** | The tool and the store are right; the world holds the wrong records, or the arguments cannot express the case | A `solution_breadth` probe declares `viable_option_count: 2` and `room/rooms.json` holds one room of that capacity. The fix is a record, not a tool. |
| **new business domain** | No domain in the catalog covers the activity at all | A university faculty portal — attestations, key audits, lease elections. User A's world routes these to "no tool at all, do it in the portal" on purpose. Adding it means a schema, a prompt, a catalog block, a domain-sync test and every affected Outline's `expected_domains`. |

New domain is high impact and needs its own approval covering all five of
those. Do not slide one in as "just another tool".

## A new store or tool is public

Anything the Builder adds — a tool, a store file, a domain — is added once, to
the shared catalog, unqualified by persona. It is not scoped to the persona
whose World Design forced it. Tag it `layer: core` when a second persona is
already known to need it; otherwise `layer: persona:<id>` as a note about
provenance, which the next persona's writer will promote under the rule above.

## Catalogs are fixed inventory

`state_server.store.ID_PREFIXES` lists the **eighteen transactional stores** —
the ones the user and the PA create records in, and the only ones
`scripts/apply_fixture_additions.py` can write to:

`calendar/events.json` · `contacts.json` · `email/inbox.jsonl` ·
`email/drafts.jsonl` · `email/sent.jsonl` · `message/threads.jsonl` ·
`appointment/appointments.jsonl` · `restaurant/reservations.jsonl` ·
`room/bookings.jsonl` · `hotel/bookings.jsonl` · `flight/bookings.jsonl` ·
`reimbursement/submissions.jsonl` · `conference_registration/registrations.jsonl` ·
`grade_submission/submissions.jsonl` · `finance/payments.jsonl` ·
`cinema/tickets.jsonl` · `exhibition/tickets.jsonl` · `shopping/order_store.json`

Everything else is a resource catalog: rooms, flights, hotels, restaurant and
provider slots, papers, places, showtimes, exhibitions, products, recipes,
household inventory, bills, tracking, routes, forecasts. The store only reads
them back by exact match and nothing is ever minted into them.

**Consequence for probes.** A `candidate` or a `capability_limit` that lives in
a catalog is a claim that the fixture already holds that record. It must be
seeded by hand before any session runs — `fixture_additions` cannot reach it,
and writing one against a catalog is an error, not a shortcut. Where the world
does not hold it, the fixture is what changes.
