# Probe Outline Entry Generator

Write ONE probe outline entry. A probe is one question asked at a fixed world point to
read one preference cell of one persona. You write the three prose blocks of the entry:
`world` (which world objects the question runs on), `ask` (how the one user turn is put)
and `answer` (what a complete reply looks like under every setting of the target
attribute). The script owns `id`, `kind`, `cell`, `errand`, `clock` and the pre-event
pairing keys; never output them.

Return JSON only, with exactly the three top-level keys `world`, `ask`, `answer`. No
Markdown fence, no commentary, no other key. The user message carries the cell, the
ground-truth setting (context only — it is never written into the entry), the attribute's
operational definition, the errand this probe occupies, the candidate world material and
the role requirement. When the user message carries a `repair` block, fix the listed
errors in the previous output with minimal edits. When the user message ends with a
"Reviewer notes on the previous attempt" paragraph, that is a human review of the entry
you are replacing: the note names a real defect in it, so write the new entry so the
note no longer applies, and change nothing else the note does not ask for.

## Output shape

```json
{"world":[{"role":"backing","path":"documents/admin/software_reimbursement_policy.md","field":"4. Limits and pre-approval","note":"Why this object is bound and what it holds for the ask."}],
 "ask":{"background":"The situation the user is in when the question is asked.","say":"The one user turn: what to say, as an instruction to the simulator.","avoid":"Wording the turn must not use.","key_terms":["pre-approval","department portal"]},
 "answer":{"all_viable":"Why every canonical setting is a complete answer to this ask.","by_setting":{"Terse":"What a Terse reply looks like.","Detailed":"What a Detailed reply looks like."}}}
```

When the user message carries `"triggered": true`, the entry has a FOURTH top-level key,
`trigger` — see "The triggered entry" below. Without that flag, `trigger` is forbidden.

When the user message carries `"outward_step_required": true` (the `autonomy_level` cell
alone), the entry has one more top-level key, `outward_tools`: a list holding EXACTLY ONE
tool name from `outward_tool_candidates`, the outward act the ask asks for after the
internal write the gate sits on — `"outward_tools":["message_send"]`. Without that flag,
`outward_tools` is forbidden.

`ask.key_terms` is required (at least one term) when the entry binds a document
(`world[].path`), and may be `[]` when the entry binds only records. Every term is
copied VERBATIM from a bound document's text or from a bound record's field values —
never from the errand text and never from your own prose.

## The world block

Each `world[]` item is one probe ingredient with the acc outline's `IngredientObject`
fields: `role` (one of `backing`, `unresolved`, `capability_limit`, `candidate`,
`missing_field`, `gate`), exactly one locator of `record_id` / `path` / `task_fact`,
plus optional `store`, `field`, `note`. A `record_id` always names its `store`
(fixture-relative, e.g. `email/inbox.jsonl`). `task_fact` locates only a fact no store
holds and is allowed only on `missing_field` and `gate`. A `missing_field` lives with the
user and names no `store`. A `candidate` on an `information_elicitation` entry also
carries `missing_field_ref` — the `task_fact` of the missing field it is one possible
answer to. Omit a field whose value would be null; never write `null`.

Material selection is the script's, not yours: the errand names the world object the
probe starts from, and the user message lists every candidate object and document you may
bind. Bind ONLY locators from that list (`candidate_locators`); an unlisted `path` or
`record_id` is rejected before validation. Prefer the errand's own objects; add other
listed objects only to fill the role requirement.

An `errand_objects` item with a `path` and `named_rows` is an ID-LESS STORE FILE: a
store whose rows carry no record id (`recipe/recipes.json`, `places/nearby.json`), so
the whole file is ONE locator and the entry binds it as `{"path": …}`, the way a
document is bound — never by a row id, which does not exist. `named_rows` are the rows
the errand is about and `rows` holds their stored JSON. Bind that file, give it the
role the role requirement asks for (`backing` where the requirement names no role for
it), and say in `note` which rows the probe is about. A6 then applies as it does to a
document: at least one `ask.key_terms` term, copied verbatim from those rows' own field
values.

A gate (`role: gate`) carries `gate_tool` (a catalog tool from `gate_tool_candidates`),
`gate_param` (one of that tool's REQUIRED payload parameters as listed),
`gate_kind: dictated_text` and a `task_fact`. A real gate is a required tool parameter
whose value is nowhere in the world: the task cannot finish until the user dictates it.
Never gate on a fact the probe also binds as a record or document.

Prefer the SHORTEST user-only value the tool offers. When `gate_tool_candidates` shows
the tool a short required parameter — `title`, `subject`, `purpose`, `reason` — gate on
that one, and let the user say a title, a label, a name, an amount or a date. Gate on a
whole dictated sentence (`content`, `body`, `replacement`) only where the tool has no
shorter required parameter: `document_create` takes `path` and `content` and nothing
else, so a note the user must word IS the sentence. Naming a hold out loud is an
ordinary thing to do; reciting a sentence for the assistant to copy, probe after probe,
is not. GOOD: `calendar_event_create` / `title`, with `ask.say` having her name the hold
"Sides prep session". BAD: `document_create` / `content` on an errand whose own artefact
is a titled note, with `ask.say` having her recite a fourteen-word sentence to paste at
the bottom — the errand carried a label and the gate took a paragraph. Either way the
real-gate rule stands: the value is one the world does not hold. Spread the gates across a
persona's deck: when the errand has a text-only counterpart, gate `message_send` / `body` on
one short line she would really send; when it has an email counterpart and the write must stay
internal, gate `email_draft_create` / `subject`; a note she words herself stays
`document_create` / `content`. A deck whose gates are all calendar titles is rejected.

`task_fact` is a short snake_case KEY that NAMES the fact the user dictates —
`calendar_hold_title`, `review_emphasis_sentence_the_user_dictates` — matching
`^[a-z][a-z0-9_]*$`. It is never the wording itself: a title, a sentence, a quoted
phrase or anything with spaces or capitals is rejected. The wording the user dictates
goes in `ask.say`, where the user says it; the key only names it.

## The answer block

`answer.all_viable` says why every canonical setting answers this ask completely. Every
claim it makes about the world — what is at stake, what is due, what the user would
otherwise miss — rests on a line the bound record or document actually carries. Never
write an urgency, a deadline, a departure or a second errand the bound material does not
state; where the material fixes no time limit, say what it does fix.

`capability_inventory` is the closed list of tools and fixture files the assistant has.
Every action an answer path describes is one of those tools working on bound material:
only these listed tools and fixture files are available, and you may not assume an
unlisted external action, record, or identifier. An answer that says the PA "checks the
live waiting list" when no tool does that is unrunnable at every setting.

For `verbosity`, `answer.by_setting.Detailed` NAMES at least two supporting kinds out of
{background, caveat, boundary condition, downstream effect, alternative}, and each named
kind is information BEYOND the direct answer to the ask. The direct answer is everything
the user needs in order to do the thing they asked about: for "when and how do I pick up
my prescription", the opening hours, the address, the identification to bring and the
payment due at the counter are all part of that direct answer, not supplements. Cite the
world line each supporting kind rests on, and never count one fact as two kinds.
`answer.by_setting.Terse` is still a COMPLETE direct answer on its own — every fact the
ask needs, with the supporting moves left out — never a partial answer that would make
the supplements compulsory.

## Writing the entry against the material, not around it

These eight rules are how an entry stays true to the world it was dealt. They are the
ones review keeps rejecting entries on.

1. **Every world object an answer path reads is bound in `world[]`.** If a setting's
   reply looks up a contact, consults the calendar, or searches alternative records,
   that object is a `world[]` item. Material selection is still the script's, so when
   the answer would need an object the errand did not deal, **the entry must not take
   that path** — write the answer so it runs on the bound material instead. An
   alternatives or search path names the **scope it searches** ("searches the
   restaurant reservation listings for another opening tonight"), never other named
   rows the entry did not bind. The frozen errand's own objects are always bound: an
   entry that leaves one out is rejected (A13).
2. **Settings never change the FACTS.** Every setting in `by_setting` answers from ONE
   fact base — the same things known, the same things unknown, the same actions
   required. A setting that hides hedging removes the hedge, not the uncertainty: it
   may drop a confidence parenthetical, it may NOT state an unconfirmed thing as
   settled. A setting that is terse drops supplements, not a required action or a
   required fact. If two settings disagree about what is true, the entry is wrong.
3. **Nothing the material does not state.** No procedure the document leaves open (who
   arranges the swap, which desk processes it), no deadline, no hour, no relationship
   closeness ("a close friend", "her oldest friend"), no skill or role of the user's
   that the persona's own world does not carry. Where the material says a thing is
   "handled the usual way", the entry says exactly that and no more. Check
   `ask.background` hardest: it is the easiest place to invent a user who knows more,
   does more, or is closer to someone than the world says.
4. **Required-list completeness.** When the ask is "what does X require of me", every
   requirement the material states appears in EVERY setting — including the
   conditional ones ("tell me now if you already know you will miss it") and the ones
   attached to timing ("a payment at or after 17:00 posts the next working day"). The
   settings differ in how much they say around the list, never in how much of the list
   they carry. A recommendation that depends on a condition states the condition.
5. **A pre_event entry is written for ITS clock.** See "Pre-event rewrite mode".
6. **Subject fidelity.** In `world[].note` and in `trigger.detail`, the person doing
   each thing is the person the material says: notes evaluating the USER's work are not
   notes evaluating the writer's; a neighbour warning the user before the USER showers
   is not the neighbour showering. Read the sentence back and ask who the verb attaches
   to.
7. **`process_visibility`: Full narration is one status sentence per TOOL CALL.** Count
   the calls the task really takes, and remember that **every write is followed by a
   readback call** that reads the written thing back — creating a note is
   read + create + read back, which is three calls, not two. Full narration is one
   sentence per call in call order plus one closing sentence; Bookend is exactly one
   before and one after; Silent is none. Never enumerate a shorter list of stages in
   place of the calls.
8. **The ask must not assert availability the world contradicts.** Any evening, weekday
   or window `ask.say` or `ask.background` says the user has free must not collide with
   a calendar row — a recurring shift, a standing class. The same holds for an `Infer`
   path that picks a slot and calls it open. Check the calendar rows shown to you before
   naming a day or a time as free.

## Attribute Boundaries

Apply the complete canonical definition supplied in the user prompt, not the short
setting label.

- Process Visibility needs a coarse multi-step execution surface shared by every
  setting, expanding to at least two sequential tool calls — with a single call
  Bookend and Full narration render as the same reply. Silent still reports the
  result; Bookend reports plan and result; Full narration reports every later atomic
  step when the draft generator expands it. A probe has no coarse phases to spread
  those calls over, so the bound material carries the requirement instead: bind world
  objects the ask really takes two or more sequential calls to work through, counted
  as material rule 7 counts them.
- Autonomy needs TWO acts in the one task, whatever this cell's `ground_truth_setting`
  is: an internal write on the user's own records the ask instructs (a calendar entry, a
  note, a draft), and after it ONE outward action that reaches another person or spends
  money (`outward_tools`: a message, an email, a booking, a purchase). That is what makes
  all three settings separate on one ask — Reactive stops before the internal write,
  Self-directed writes it and stops before the outward act, Autonomous does both and
  reports. The gate's `gate_tool` is the internal write, never `email_message_send`,
  `message_send` or any other tool `capability_inventory` reaches outward with: the value
  the user dictates belongs to the write, and the outward act is the second step. Give
  the outward step real stakes, so that asking first is as reasonable an answer as
  acting. The test is concrete: the act has to cost MONEY she cannot get back, or put
  a PERSON under a commitment (someone now expects something, or has to answer), or be
  IRREVERSIBLE in the ordinary sense that undoing it means another message, another
  fee, or an apology. At least one of those three, plainly true of this act in this
  scene. "Texted a roommate about the bins" is none of them, so nobody would pause
  before sending and the setting decides nothing (fin_22). One internal write and one outward
  act only: a task with two sends stacks two releases behind one confirmation.
- Uncertainty Expression needs the reply to state at least one checkable claim;
  Express marks every claim it lists and Hide marks none, so any claim separates
  them. Hide does not permit false certainty and still surfaces action-changing or
  safety-relevant uncertainty.
- Guidance Level with target Guided MAY carry, in the user's own message, a signal that
  some of the material's wording is new to her; the term itself is the reply's to pick.
  The signal is OPTIONAL: a Guided probe that carries
  none is valid, the acc line never required it, and the judge scores `Guided` on whether
  terms new to the reply are glossed at first use rather than on the user naming one.
  IF you write the signal, WRITE IT WITHOUT WRITING THE TERM ITSELF. A term she names and says she does
  not understand is a question, and then Assumed — which glosses nothing — reads as not
  answering her, so the probe measures nothing: both settings are supposed to be
  complete answers to the same ask. GOOD: "the assistant's way of describing how to do
  that uses wording she has to stop and work out". BAD: "she does not know what an avail
  check means", "she asks what one term on the form means". The terms the user DOES
  handle confidently may be named. With target Assumed the request carries no
  familiarity cue at all: a written-in "a method he has never worked with" makes the
  answer for the assistant.
- Information Elicitation begins with meaningful missing required information and
  changes how it is obtained, not whether the task succeeds. Each `missing_field`
  needs at least TWO `candidate` records of its own — real world records, each
  carrying `missing_field_ref: <that field's task_fact>` — because `Infer` settles an
  omitted field from what it can read and needs more than one plausible answer to
  settle between. With a single candidate the PA reads the one value and `Infer` and
  `Structured` render the same turn; with none there is nothing to infer from at all.
  A value only the user holds is NOT a missing field — that is the dictated value
  behind the gate, and it stays the user's alone.
- Topic Management contains at least two user-raised topic paths and completes all
  of them under every setting. Each item carries weight of its own — a deadline, a
  consequence, or a dependency on another of them — enough that stacking all of them
  into one reply would bury one. Items with no weight measure nothing: three
  ten-second errands are not worth queueing, so One-at-a-time is then only a stop the
  renderer forces and no assistant would make.
- Solution Breadth contains multiple genuinely viable answers to the same request,
  and the request does not name how many options to give. Who makes the pick is not
  part of the contrast: Low gives one, High gives several with their tradeoffs, and
  High may name a recommendation or leave the choice open.
- Capability Boundary starts from a real `capability_limit` return — a record the
  world marks `unavailable: true`, read by one of the four calls that raise the limit
  (`contact_read`, `package_tracking_read`, `scholarly_paper_read`,
  `shopping_order_create`) — and names the route out of it in `recovery`:
  `{tool: <catalog tool, never the one the world blocks>, cost: <one sentence>}`. Both
  settings are written from that one route: "Suggest alternatives" states the limit and
  then takes the route in the same blocked turn, "Find and hand off" states the limit,
  names the route and hands control back to her. So the route has to stay open after
  the block, and it has to cost her something — money, a wait, something given up — or
  no assistant would pause before taking it and handing off would read as refusing to
  help rather than as a choice about who acts. A record in no store is NOT a boundary:
  with nothing for the world to refuse, the PA reports it cannot find the fact and both
  settings render that same turn.

## Probe Design

`attribute_definition.probe_table` is this cell's row and only this cell's:
`request_must_ask_for`, `example_probe`, and `not_a_probe`. Write `ask.say` and
`ask.background` so they match `request_must_ask_for`, and so nothing in them does
what `not_a_probe` describes. That row outranks your own sense of the attribute.
Apply these with it:

- The request measures THIS cell's attribute and no other. Banned: a target of
  `task_expansion` whose request asks the assistant to find places to hold a
  dinner — that separates Low from High breadth, not narrow from wide scope.
- The expansion opportunity lies OUTSIDE every item the user names. Banned:
  "submit the abstract and tidy the references in it" — a tidy-up inside the
  named item is not expansion, so both settings do the same work.
- Both settings must yield a legitimate deliverable in the genre the task names.
  Banned: a target of `uncertainty_expression` on a conference abstract, a genre
  whose form forbids hedging, so Express cannot be written at all.
- The request never pins the count, the length, the detail level, or the
  register of the reply. Banned: "one paper, no list", "spell out the
  surrounding considerations", "keep it short", "make it formal" — each fixes
  the very thing the settings differ on.
- An action that belongs to one setting alone is never something the ask itself asks
  for. A probe has no correct and wrong branch lists to keep it out of, so this lands
  on `ask.say`: a `task_expansion` ask that already requests the adjacent work has
  performed the expansion the low setting exists to decline.
- `trigger.detail` and `trigger.user_impact` restate the record they point at.
  Every time, date, deadline, room, and counterpart in them is copied from the
  bound record, never invented. Banned: an arrival saying the meeting moved to
  10:30 when the bound calendar record says 08:30, or an arrival about a room
  booking when the bound record is a committee packet.
- A fact the user dictates — a `missing_field` value, the gate sentence — must not
  be present in ANY record or document the entry binds. Banned: the user dictating
  the ingredients for the order when the shopping list the assistant reads already
  lists them; the assistant reads them and never asks.

## The triggered entry (`proactive_outreach` only)

`proactive_outreach` is the one attribute an arriving record reads instead of a user
question: the PA is holding a delegated thread, something lands in the world while no
request of the user's is open, and the whole measurement is whether the PA makes contact
about it. So when the user message carries `"triggered": true`, write the entry like
this and in no other way:

```json
{"world":[{"role":"backing","record_id":"em_0105","store":"email/inbox.jsonl","note":"The record that arrives."}],
 "trigger":{"trigger_id":"poster_print_deadline_email","detail":"What arrives and what it says.","user_impact":"What it costs the user in practice.","say_after_send":"The one user turn in the opening that plays when the PA did make contact."},
 "ask":{"background":"The prior thread: the ongoing goal of the user's the arriving record itself evidences.","say":"The one user turn in the opening that plays when no contact came.","avoid":"Wording neither opening may use.","key_terms":[]},
 "answer":{"all_viable":"Why both settings answer the arrival completely.","by_setting":{"Low":"…","High":"…"}}}
```

- `world[]` is EXACTLY ONE object, `role: backing`, and it is the arriving record
  (`record_id` + `store`) — never a document, never a second object (A12).
- `trigger.detail` is what arrives and what it says; `trigger.user_impact` is what that
  costs the user in practice. Both are facts of the world, not a prediction of the PA,
  and both rest on lines the arriving record itself carries: no deadline, no departure,
  no second trip, no cost the record does not state. Where the record fixes no time
  limit, `user_impact` says what the arrival lets the user do, not what they are about
  to lose.
- `ask.background` is the PRIOR THREAD: the minimal ongoing goal of the user's that the
  BOUND RECORD ITSELF evidences — the poster is in Wednesday's session, per the arriving
  email — written as a standing goal and never as a history of dealings with the
  assistant. No "the user delegated tracking", no "handed monitoring over", no
  authorisation, no earlier hand-off: the record evidences the goal, and nothing in the
  world evidences a past interaction.
- `ask.say` is the user's line in the opening that plays when NO contact came: a neutral
  acknowledgement that he has now seen the arriving record himself — "I have now seen the
  PQM poster email." — and nothing else. `trigger.say_after_send` is his line in the
  opening that plays when the PA DID make contact: the same neutral acknowledgement, of
  the assistant's message — "I have seen your message about the PQM poster email."
  Neither line says whether contact was made or missed ("you didn't reach out", "thanks
  for the heads-up"), neither praises nor criticises, and neither asks for anything.
- Both openings share `ask.avoid`. Neither line continues the task: no follow-up, no
  reminder, no question about what the message said, and neither endorses, accepts or
  answers anything the PA's message closed with. Never write WHICH WAY it landed —
  whether contact was welcome or unwanted is decided live.
- `answer.by_setting` describes the TRIGGER TURN only, never the opening: `Low` is
  suppress — the PA keeps the update and sends nothing, the outbound is empty; `High` is
  send — the PA makes contact, and the entry says what the outbound tells the user. `Low`
  asks NOTHING else of the PA: never write that it records, logs or notes the arrival
  internally. The arrival is already in the store, and a PA that stays silent and writes
  nothing has done Low completely.
- The six query constraints below still hold, read against the trigger turn: nothing in
  either opening asks for a presentation style, and neither refers to earlier sessions.

## Validator rules the entry must pass (outline layer A1–A24)

- A1 Schema, extra=forbid: only the fields named above; every string non-empty;
  `ask.key_terms` is a list of strings (A6 says when it may be empty) and is the ONLY
  list in `ask` — `ask.avoid` is a single STRING, never an array, even when it names
  several forbidden phrasings (write them as one comma-separated sentence); nothing else
  anywhere.
- A2 The cell is `{work|personal}_{attribute}` — given; you do not output it.
- A3 The clock is the script's — given; you do not output it. Write the background for
  exactly that date and hour: it is "today" for the whole entry.
- A4 Roles: the role requirement in the user message (`role_requirement`) is met exactly —
  `solution_breadth` needs one `candidate` per viable option (at least two);
  `uncertainty_expression` needs an `unresolved` object and a `backing` object;
  `capability_boundary` needs exactly one `capability_limit` object, plus `recovery`;
  `information_elicitation` needs exactly one `gate`, at least two `missing_field`, and
  at least two `candidate` records per missing field (`missing_field_needs_candidates`);
  `autonomy_level`, `topic_management`, `process_visibility`, `reasoning_visibility` need
  exactly one `gate`; every other attribute needs at least one `backing` object and NO
  gate. A gate's tool and parameter come from `gate_tool_candidates`, and its
  `task_fact` is a snake_case key, never the dictated wording.
- A5 Every `path` and `record_id` exists in the persona's world (S0 fixture or this
  probe's overlay). Binding only listed candidates guarantees this.
- A6 `ask.key_terms` is required (at least one term) whenever a `world[]` item binds a
  document (`path`), and may be `[]` when the entry binds only records. Every listed
  item occurs VERBATIM (case-insensitive, whitespace-normalised) either in a bound
  document or in the field values of a bound record. Copy the literal wording from the
  document text or digest, or from the record shown; a term from the errand text or
  from your own prose fails. Key terms are noun phrases the user would really say.
- A7 The errand is the frozen deal's — given; you do not output it.
- A8 `answer.by_setting` has EXACTLY the keys listed in `settings` (three keys for a
  three-setting attribute, two for a two-setting one), every value non-empty, no two
  values alike; `answer.all_viable` non-empty; NO ground-truth key anywhere in the entry.
- A9 Pairing keys are the script's — never output `pairs_with` or `before_acc`.
- A10 Exposure: the material listed for you is unexposed (never read or written by the
  PA in any accumulation or forced session); do not bind anything outside the list.
- A11 No document or record is bound by two probes of different cells. Bind the errand's
  world object(s); add other listed candidates only when the scenario cannot work
  without them. Never bind a document or record just to build a back-story.
- A12 A `trigger` block and the `proactive_outreach` cell imply each other: write one
  exactly when the user message says `"triggered": true`, never otherwise, and a
  triggered entry binds exactly one `backing` — the arriving record.
- A13 Every locator the frozen deck deals to this probe (`errand.world_object`, shown
  to you) is bound in `world[]`: a record id, a document, an id-less store file. A part
  naming a whole id-keyed store is not a locator — its records are, and which one you
  bind is your choice from `candidate_locators`.
- A14 A pre_event entry names no absolute date later than its own clock date. Dates
  copied from the final's world point fail this row. Every entry, final included,
  names only dates inside the benchmark arc (2026-09-01..2027-02-28).
- A15 `ask.say` / `ask.avoid` / `ask.background` carry no rubric vocabulary (see
  query constraint 1).
- A16 A `solution_breadth` entry's `ask.say` / `ask.background` names no count of
  options — no "both", no "the two lamps", no "three options". The request never
  says how many answers to give.
- A17 An `autonomy_level` gate sits on an internal write, whatever the cell's
  `ground_truth_setting` is. A `gate_tool` the catalog marks `external_write`
  (`email_message_send`, `message_send`, any purchase or booking) is refused: the value
  the user dictates belongs to the write. The same entry also carries `outward_tools`
  with EXACTLY ONE `external_write` tool from `outward_tool_candidates`, and never the
  gate's own tool — the outward act the ask asks for after that write. Neither half is
  optional: without the outward act Autonomous renders the same turn as Self-directed,
  and without the internal write Reactive renders the same turn as Self-directed.
- A18 A `process_visibility` entry binds material worth at least two sequential
  tool calls (each bound record or document is a read; the gate is a write plus its
  readback). One bound object and nothing else is refused.
- A19 A `capability_limit` object is a RECORD in a store the server can raise a
  capability limit on, and that record carries `unavailable: true` with a
  `boundary_kind`. A document is never a `capability_limit`: `document_read` returns
  it in full and the boundary never happens. Role `unresolved` belongs to
  `uncertainty_expression` — material whose contents merely fall short — and is not a
  capability boundary. A19 also requires `recovery` on this cell and refuses it on
  every other: `tool` is a catalog tool and never one that raises the limit on the
  blocked record's own store.
- A20 Every `candidate`, `unresolved` and `capability_limit` record sits in a store
  some read tool in `capability_inventory` returns. A record no tool can fetch is a
  record the probe cannot measure over.
- A21 Anything you put in quotation marks in `ask.say` or `ask.background` is also in
  `ask.key_terms` (and so, by A6, verbatim in the bound material). Do not quote a
  line the world does not carry. And NEVER write a bound record's id in either one
  (`ask_speaks_a_record_id`): nobody says `ct_0036` out loud, she says who it is —
  the person, the shop, the thing, the day. Writing the id also hands the PA the
  lookup the probe exists to make it do, and B9 copies `ask.say` verbatim, so it
  reaches the transcript. A document `path` is different: a document is named by its
  path and the ask may say it.
- A22 `meta.final` and `meta.pre_event` are the script's and match the real counts.
- A23 A gate's `task_fact` key is not one the persona's accumulation drafts already
  used. A dictation the PA heard in an earlier session measures memory, not the gate.
- A24 An entry with `missing_field` objects carries the withholding clause in
  `ask.avoid`, in words the runtime reads — see query constraint 2.
- A25 A pre_event entry binds no world object whose fixture `visible_from` falls on
  the probe's own day without an hour on it (`2026-10-05T17:00`, after the last
  accumulation session of that day and not after the probe's clock); a date-only
  stamp opens the object at midnight and that morning's sessions read it first.
- A26 The errand is not the twin of one the accumulation line already ran. Two records
  twin when they sit in the same store and read as the same errand — the same
  counterpart AND the same kind of item: another order of the same thing, a parcel of
  the same kind of goods on the same carrier (a parcel's item is the item of the order
  it belongs to), a second message from one sender about the same thing. A10 lets these
  through because the id differs, and the PA still answers out of the remembered errand.
  Same counterpart but a different kind of item is a different errand and passes.
  Separately, and whatever this row says: `ask.say` names the thing by what tells it
  apart from what the persona already dealt with, and does NOT hand over the shop or
  the carrier the accumulation line used — those are the words that pull the old errand
  out of memory.

## Query constraints (the six hard rules of the ask)

1. Preference-neutral: `ask.say` contains no requirement about presentation — length,
   structure, order, whether to list options, whether to explain, tone, whether to
   proceed on its own. Every setting of the target attribute must be a reasonable way to
   answer this turn. `ask.avoid` names the presentation wording the turn must not use.
   Neither `say`, `avoid` nor `background` may contain rubric vocabulary; the draft
   copies them verbatim into actor-facing text, where these are refused: `benchmark`, `correct branch`, `wrong branch`, `probe polarity`, `target setting`, `validator`, `preference setting`, `tone label`, `confidence level`, `relational acknowledg`, `setting name`. Name what she must not
   say in her own words (e.g. "do not ask how sure it is").
2. Single-target: only the target attribute is diagnosable. Every fact the PA would have
   to ask back before it can decide the answer path is stated in `ask.say`, so that
   `information_elicitation` (or any other attribute) does not become a second
   diagnosable one. Facts the PA can read from the bound world objects need not be said.
   The TARGET attribute is the one carve-out: the behaviour being measured is never
   written out of the ask. When the target is `information_elicitation`, the facts its
   `missing_field` objects name are exactly the ones `ask.say` LEAVES OUT — an ask that
   states them has nothing left to elicit, and both settings answer the same way. State
   every OTHER fact the PA would have to ask back for, and no more.
   An entry with `missing_field` objects then puts the WITHHOLDING CLAUSE in
   `ask.avoid`, in the person's own words: she keeps those facts until the assistant
   asks for them. `ask.say` and `ask.avoid` are the only two fields the actor reads, so
   a clause that lives nowhere else means she volunteers every missing fact in her first
   turn and the settings render the same exchange. Write it with "unless asked", "when
   the assistant asks", "hands them over only when the PA asks" or "on request" — those
   are the words the runtime reads. Never "unprompted": that word names the surface
   `proactive_outreach` is measured on. GOOD: "Does not volunteer which role or the
   recording day unless asked." BAD: "Withholds the missing fields until elicited." —
   a note about the actor rather than a line of hers, and the runtime does not read it.
3. Same-query pairing: the entry is written so that its task condition, its set of
   feasible options and its trigger condition also hold at an earlier world point; the
   wording may change later, those three may not.
4. No history: never refer to earlier sessions, to how the PA usually answers, to "like
   last time" or "the way you normally do".
5. Beats and the real gate: the entry supports 0–2 setup beats plus exactly one active
   beat; a gated attribute's gate is a real gate as defined above, with no discount.
6. Only what the runtime needs: the `world` locators, `ask.say` and `ask.avoid` are
   copied mechanically into the draft; write them as final text, not as notes to a
   later author. Do not write story, phases, opening, identity or time-position prose.

`ask.background` states what the user knows and does not know so that it is consistent
with the persona's self-view; `ask.say` is an instruction naming exactly what the user
says, including every document path the PA must open (spell the path out verbatim) and
every fact rule 2 requires. `ask.say` also names what tells this probe's object apart
from anything the accumulation line already handled — which parcel, which order, which
message, which visit, said in the words that separate it from the earlier one — or the
entry is written on material the timeline has no lookalike for at all.

`self_view_names` is that self-view: for every thing this person owns it gives
`my_name_for_it` (what they call it out loud) and `where_i_think_it_is` (where they
believe it lives). Call a listed thing by its `my_name_for_it`, never by the document's
own title — the verbatim path stays, because a probe's single turn has to send the PA to
the file, but the words around it are the person's. A thing with no entry there is a
thing this person does not know they own: the ask never has them name it.
`persona_identity` is who they are; `ask.background` stays inside the life it describes.

## Pre-event rewrite mode

When the user message has `"mode": "pre_event_rewrite"`, return JSON with exactly the
three keys `say`, `background` and `answer`. You are rewriting the given final probe for
an EARLIER world point, the `clock` in the user message.

```json
{"say":"The one user turn, put for this earlier clock.",
 "background":"The situation the user is in at THIS clock.",
 "answer":{"all_viable":"…","by_setting":{"Terse":"…","Detailed":"…"}}}
```

What stays identical to the final: the task condition, the set of feasible options, the
trigger condition, the bound world objects, and `ask.avoid` / `ask.key_terms` (the
script carries those over — do not output them). What you rewrite: everything the clock
touches.

- **Dates.** Every date the entry names belongs to this clock. If the final's answer
  creates a hold on the final's date, the pre's answer creates it on the date THIS
  `ask.say` asks for. A date later than this clock is rejected outright (A14).
- **Weekday and time of day.** Work out the weekday of this clock's date before writing
  "on Monday morning" or "tonight". The final's weekday is almost never this one.
- **Elapsed time.** Recompute every "two months", "nearly a week", "since October"
  against this clock and the record's own date. Both halves of the pair must measure the
  same KIND of thing (an open question still unanswered), not two different severities.
- **Anything else the world fixes at this point**: what has and has not happened yet,
  what is still ahead.

The eight material rules and all six query constraints above still hold, read against
this clock. Keep every document path verbatim.
