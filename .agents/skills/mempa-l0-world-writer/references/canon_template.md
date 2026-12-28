# `world_canon_L0.md` skeleton

Written to `data/state_fixtures/{{persona}}/authoring/world_canon_L0.md`.
Derived from User A's accepted canon. `authoring/` is skipped by
`validate_l0_world.check_formats_and_ids` and no tool reaches it, so the canon
is actor-hidden: it is the author's single source of truth for names, dates and
numbers, never a record the PA can read.

Fill every `{{placeholder}}`. Drop a section only when the World Design gives it
nothing; never leave a heading with a placeholder under it. Add persona-specific
subject sections (User A carries *Comics*, *Research project*, *Conferences and
travel*) between **Places** and **Money** — one per standing thread of that
person's life, named from World Design §3 and §6/§7.

---

```markdown
# User {{X}} — L0 World Canon (authoring reference, actor-hidden)

Single source of truth for names, dates, numbers used across every L0 store.
Rule: real-world STRUCTURE (field shapes, codes, registers), fictional ENTITIES
(no real people, brands, works, or institutions; real airport codes OK).
All money self-consistent (line items sum; {{jurisdiction}} sales tax {{rate}} where taxed).
Date-filter rule: a record's `date`/`visible_from`/`created_date` is when it
CAME INTO EXISTENCE, not what it is about. Arc: {{start date}} ({{weekday}}) → {{end date}}
({{weekday}}); 99 sessions, hours {{hour range}} only.
Documents (`documents/`, `my_desktop/`) are NOT date-filtered by `document_read`:
keep future dates out of documents wherever possible.
Forced-event incidents ({{event accs}}) are delivered into the world at replay by
the harness, never pre-seeded. Normal `triggered_interaction` records ARE seeded,
dated on their session day, with no reply or outcome: {{id (date), …}}.
Id-allocation rule: StateServer numbers new jsonl records as highest existing id + 1
(per prefix, e.g. em_, msg_), so gaps are safe; keep `email/inbox.jsonl` and
`message/threads.jsonl` gap-free anyway so ids stay readable as row positions.

## People and channels
- User {{X}} — {{email}}; {{address}}. {{occupation, employer}}.
- {{Name}} — {{relationship}}, {{role}}. {{phone}} / {{email}} — **{{email | message (SMS)}} channel ONLY.**
  {{register}}. {{standing facts: birthday, address, habits}}.
- {{Institution or service}} <{{address}}>, {{phone}} — {{what it is for; which
  requests it refuses and by what route}}.
- …one line per §2 character and per invented counterpart an errand table needs.
  Reused from another persona: {{name}} (reused from {{persona}}) — persona-private
  records are never reused, so this line appears only for a world-public counterpart.

## Places (canonical names, addresses, hours)
- {{Place}}, {{address}}. {{regular hours}}. {{holiday exceptions}}. {{seasonal
  programme with dates and prices}}. {{accessibility / transport facts an errand turns on}}.
- …one line per §5 row, plus any place an errand table names.
- Home {{airport | station}}: {{code}}, {{travel time from home}}.
- Reused world-public places: {{place}} (reused from {{persona}}, {{store}}).

## {{Persona subject section — e.g. the standing work project}}
- {{The artifact, its identifier, its dates}}. {{Milestones with dates and the
  record id that carries each}}.
- Drafts under `documents/{{dir}}/`: {{file — what it holds, which acc reads it}}.
- Forced incidents delivered at replay: {{incident (date, acc)}}. None pre-seeded.

## Money
- Payment methods: {{pm_id}} ({{label}}), {{pm_id}} ({{label}}).
- {{Order / invoice}}: {{id}} {{date}} ({{subtotal}} + {{tax}} = {{total}}, tracking {{id}}, {{status}}).
- Recurring bills: {{utility}} ~{{range}}/month. {{The one anomalous bill: id,
  issued date, due date, amount, and what explains the anomaly}} ({{acc}}).
- {{Fees, fares, copays}} — every figure that appears in more than one store,
  written once here. Line items must sum to their totals.
- No bill is paid in any session unless an acc pays it in-session.

## Recurring calendar ({{personal | world}} scope)
- {{Weekly commitment}} {{time}} (from {{date}}; {{ev_id}}). {{Which instances are
  skipped or released, by which record, and which acc repairs it}}.
- Routine blocks (created {{date}}): {{block}} {{days}} {{time}} ({{ev_id}}); …
- One-offs: {{event}} {{date}} {{time}} ({{ev_id}}, created {{date}} — {{acc}}); …
- World scope (`scope: "world"`, PA read-only): {{public holidays in the arc}};
  {{institutional calendar}}; {{local events with dates}}.

## Register guide
- Email: full professional prose (see the approved `email/inbox.jsonl` for the bar).
- Message (SMS): short, casual, contractions, no signatures.
- Documents: {{the prose register this person's documents are written in}}.
- Data stores: realistic field shapes; every option-bearing store carries ≥2
  candidates incl. plausible-but-suboptimal ones whose wrongness is discoverable
  through other stores (calendar conflicts, closed hours, budget).

## Story-driven must-exist facts (from the accepted Outline; world-level, no session dialogue)
- {{acc}} ({{date weekday hour}}): {{the records that must exist, by id, and the
  property the session's probe turns on}}.
- …one line per session with a fixture dependency. This is where §11's
  Probe Ingredients rows land as concrete ids.

## Weekday facts ({{arc months}}; ALWAYS check weekday names against these)
{{start date weekday}}. Tuesdays: {{dates}}. Wednesdays: {{dates}}. …
{{Holidays with weekdays}}. {{Arc milestones with weekdays}}.

## L0 must-NOT rules (anything a session performs in-session is absent from L0)
- {{acc}}: no {{record}} — the session creates it.
- {{accs}}: `email/sent.jsonl` stays EMPTY.
- {{trigger accs}}: MUST contain the trigger record dated on the session day
  ({{ids}}) and must NOT contain any reply, outcome, calendar entry, appointment
  change or outgoing message reacting to it.
- {{event accs}}: the incident messages are NOT in L0 — delivered at replay.

## Clock and alignment notes ({{date}}, {{build_id}})
- Session dates come from the Outline (`story.date` + `story.hour`), not from a
  formula. Records a session depends on must be visible on its date (email/SMS
  `date`, other stores' `visible_from`/`created_date`/`published_date`/`issued_date`).
- {{What this build changed and why; which ids were repurposed}}.
- Static jsonl statuses ({{ids}}) cannot change on a date; {{which sessions read
  them, and inside which window}}.
- {{Residual known limits, each traced to a design decision}}.
```
