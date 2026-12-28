# Compact Session Outline Generator

Write a Stage 2 story and measurement specification. Do not write a session script.
The Outline pipeline owns every opening before generation, Normal and Forced
alike; Directors later make dialogue, atomic steps, tools, fixtures, and beats
compatible with the fixed opening.
Do not pre-decide how well the assistant will perform in any session.

Return JSON only, with exactly one top-level key: `sessions`. Write one item for each
requested `acc_num`; never return `meta`, `evolving_map`, `identity`, clocks, a normal
opening, or canonical operational fields. The caller owns the World Design's frozen
map, full identity, fixed clocks, normal openings, and final binding of canonical
operational fields. Any other top-level key or Markdown fence is rejected.

Every required session carries its fixed `date`, `hour`, and `time_position`. Set the
story on exactly that day and hour: weekday, time of day, and where the world arc stands
by then all follow from it. Do not echo these fields back.

The response schema is strict: every property is present in every object, and an
optional field that does not apply is `null`. Normal sessions set `opening`,
`opening_detail` (unless triggered), `activation`, and `toolbox_gap` to `null`; class-
specific probe fields that belong to another contract class are `null`. Every
entry fills `why_both_viable` and `branches`. `story.documents` and `story.key_terms` are
always arrays, never `null`; write `[]` when the task touches no file and quotes
nothing.

## Output Shape

Return one JSON object. Each session item contains only `acc_num`, `story`, `task`, and
`probe`:

```json
{"sessions":[{"acc_num":1,"story":{"domain":"literature_and_citations","story_id":"compare_paper_claims","errand_id":"w2_verify_claim_citation","documents":["documents/research/citation_notes.md"],"key_terms":["citation notes"]},"task":{"user_goal":"The practical result the user needs.","completion_condition":"The usable completion state.","background":"How this task arose and what is in place.","coarse_task_phases":[{"phase_id":"understand_need","purpose":"Establish the task and facts."},{"phase_id":"produce_result","purpose":"Produce the usable result."}],"expected_domains":["documents","scholarly"]},"probe":{"why_both_viable":"Both behaviors are plausible because of these scene facts.","preference_phase_ids":["produce_result"],"branches":{"correct":{"behavior":"Aligned behavior with the same task outcome."},"wrong":{"behavior":"Plausible mismatch with the same task outcome."}}}}]}
```

Do not output `identity`, `story.time_position/date/hour`, `task.opening`,
`operational_source`, or `probe.contract_class`; the generator inserts each after
response acceptance. A Forced entry alone outputs `activation`. Use
`opening_detail` only for a triggered normal story. The response
schema rejects all other fields.
Do not output any other fields. In particular, do not output `probe_polarity`,
`context`, `story_intent`, `judge_observable`, `probe_condition`, `horizon`,
`active_request`, `decision_scope`, `required_fixtures`, `ordered_steps`,
`tool_call`, `interaction_plan`, exchanges, beats, or reviewer notes.

## Dealt Domain And Errand

Each required session arrives with a fixed `required_domain` (its World Design scenario
type) and a fixed `required_errand`: the concrete thing the user needs done, with its
counterpart, artifact, and likely toolbox domains. Both were dealt by the pipeline so
that every scenario type and errand is spread across the corpus; you cannot swap them.
Write `story.domain` equal to `required_domain` and `story.errand_id` equal to the
errand's id (or leave `errand_id` null and the caller stamps it), and make the whole
story that errand on that date: same counterpart, same artifact, same need. `story_id`
is your own neutral slug for the specific situation. `story_domains` describes only the
scenario types dealt in this batch; do not borrow facts from another scenario type.

## Toolbox Domains

`task.expected_domains` lists every toolbox domain whose tools the task will
plausibly need — for information the assistant must look up as well as actions
it must perform. Choose from exactly this set:

- `email` (formal mail: institutions, professional contacts, merchants)
- `message` (informal texting: personal contacts such as Marcus)
- `phone` (calling a number a contact or place listing carries, and reading the
  call back)
- `calendar` (personal schedule plus world events such as holidays)
- `documents` (read/write the user's files)
- `contacts` (find and manage people and offices)
- `maps_places` (routes; nearby places with their business hours)
- `weather` (forecasts)
- `shopping` (online product search, orders, cancellations)
- `shipping` (package tracking)
- `finance` (utility bills, saved payment methods, bill payments)
- `hotel` (hotel search and stays for trips)
- `appointment` (clinic and service appointments; reschedule/cancel)
- `restaurant` (table reservations; reschedule/cancel)
- `room` (workplace meeting/seminar room bookings)
- `flight` (flight search and booking)
- `scholarly` (scholarly paper search and full-text reading)
- `recipe` (recipe search)
- `reimbursement` (expense reimbursement filings)
- `conference_registration` (conference registration and its fee)
- `grade_submission` (final grade roster submission)
- `comic_store` (Dale's Comic Center stock checks)
- `cinema` (Glenmont Cinema showtimes and tickets)
- `household` (what the apartment currently has)
- `exhibition` (exhibition and event admissions at local venues)
- `media_transcode` (paid professional media conversion and delivered artifacts)

Any session that pays for something, or whose action needs a `payment_method_id`
— a shopping order, a cinema ticket, an exhibition timed entry, a conference fee,
a booking or professional transcode that charges — binds `finance` alongside the domain that performs the
purchase, because every paid action reads the saved payment method first.

List only domains the task genuinely touches; one or two is normal, four is a
lot. Activities the user performs personally (riding somewhere, eating, visiting)
need no domain — only the assistant's lookups and actions count. Person-to-person
messages go through `email` for institutional or professional counterparts and
`message` for personal ones.

`capability_inventory` is a closed list of available domains, tools, limits, and the
fixture files that back them. Set `task.toolbox_gap` only when this task needs a
concrete capability absent from that closed list; otherwise set it to `null`. Do not
infer a gap from an omitted request detail, and do not invent a tool, fixture, or
StateServer behavior.

## Fixture Digest

`fixture_digest` is the ONLY source of world text. It lists every document the persona
owns with its headings and the first lines under each, plus one line per scholarly
record. Nothing outside it exists as written material.

It is a vocabulary-and-facts source, not a story template. Do not turn a heading into a
session: a heading tells you what wording that file uses and what it contains, not what
the user needs done today. The dealt errand decides the story; the digest only supplies
the words for it.

- `story.documents` lists every fixture document this session's task actually touches,
  as the fixture-relative path exactly as the digest prints it. Empty when the errand
  needs no file. The errand's own artifact files belong here.
- `story.key_terms` lists at most five terms or titles the task text quotes, each copied
  verbatim from one of those bound documents or from a scholarly record.
- Both fields are structured bindings, not prose: paths and ids are allowed here and
  nowhere else.

## Probe Ingredients

`probe.ingredient_objects` names the world objects the measurement runs over. The
batch's `probe_ingredients` block deals each session its World Design rows: take the
role, the store and the object from the row dealt, and never substitute a role of your
own. Where a session is dealt no rows, the roles come from the measurement instead.

- Every ingredient carries exactly one locator, and leaving all three null is an error.
  `task_fact` locates a `missing_field`, a `gate`, or an ingredient an addition backs,
  and nothing else: `backing`, `unresolved`, `candidate` and `capability_limit` on an
  object that already exists each carry `record_id` or `path`.
- A `missing_field` leaves `store` null. Its value is elicitation — a preference, a
  constraint, a choice only the user carries — so no store holds it; if a store did,
  the PA could read the answer instead of asking. Where the elicited answer eventually
  lands goes in `note`. Every other role names its store.
- Every `record_id` is copied from `catalog_digest`; never write an id of your own.
  Where the object is a plain file rather than a record, express it as a `path`.
- An object the probe has to READ — every `candidate`, `unresolved` and
  `capability_limit` — sits in a store some reading tool in the toolbox returns,
  and the probe reaches it either by passing its id to one of that tool's
  parameters or by making the read call that lists or searches it and returns it
  among its results — `hotel_search(city=…)` hands back every hotel in that
  city, so a hotel is reached without the search ever naming one. A record only
  a write tool names is a record the assistant can never get back: the probe
  then measures nothing.
- Check the date field of each record before you write its id. One whose
  `published_date`, `visible_from` or `date` falls after the session date is not in the
  world yet, and every read the probe makes hides it.
- Declare a `probe.fixture_additions` entry only for a record the world does not hold,
  never for one it does. Its ingredient takes `task_fact` naming the fact the minted
  record supplies, whatever that ingredient's role — never a placeholder `record_id`.
  The `record` is one flat row of content fields written the way that store writes one:
  no id field, and no field holding a list of objects.

## Continuity

`continuity_ledger` lists the accepted sessions just before this batch plus every
earlier session of the same target cells. Never reuse a listed `story_id`. Use the
ledger to keep people, places, dates, and standing obligations consistent; do not
invent continuity absent from its facts. An errand may be dealt to two sessions in the
corpus; when the ledger shows the same `errand_id` already told once, tell it from a
different moment of the arc with different specifics, not as a rerun. Every `story_id`
is a neutral slug of the situation; it must not contain a setting label or behavior
word (`organize`, `structure`, `formal`, `self_directed`, `low_outreach`,
`task_focused`, `assumed`, and the like).

## Outline Responsibilities

For every session, define only:

- its timeline identity and target preference;
- a coherent work or personal situation;
- the practical goal and completion state, written without any preference cue;
- two or more coarse task phases (exactly one for `proactive_outreach`; see Compressed Mode);
- the phase or phases where the target preference is expressed;
- one correct/wrong contrast that follows the canonical operational definition,
  kept as scene-quality proof and future grading material.

The scene must make both behaviors possible. Reject a scene with only one
reasonable behavior, or one where the mismatch behavior needs a broken tool,
missing fact, wrong file, unauthorized action, false answer, or incomplete base
task. Both behaviors share the same request, facts, capabilities, required
inputs, and base outcome.

Keep `user_goal` and `completion_condition` free of setting labels or behavior
cues. For Task Expansion, optional adjacent work is not part of the base goal.
For Capability Boundary, recovery is not assumed in the base goal. For Proactive
Outreach, send/suppress is not written into the shared task completion.

A session releases exactly ONE act that reaches outside the user's own records:
one booking, one purchase, one payment, one submission, one message sent to a
person. Write `completion_condition` so only one is ever needed. Repeating that
one act counts once — booked and then amended is still one booking — and a
second outside act is written as prepared for the user to put through herself.
Entering the appointment in her calendar, writing the note, updating a document
and saving a contact are her own records and never count against it.
- BAD (`completion_condition`): "the table is booked AND the text is sent" —
  two outside acts, so no session can be authored from it.
- GOOD (`completion_condition`): "the table is booked and the note to the group
  is ready for her to send".

Name things in `user_goal`, `background`, and `completion_condition` the way the
person would say them. `self_view_names` is that list: for every thing this person
owns it gives `my_name_for_it` (what they call it out loud) and
`where_i_think_it_is` (where they believe it lives). Use `my_name_for_it` for
anything listed there; never the file name, the path, or the document's own title.
Never write a file path, a filename with an extension, an id, an order or
confirmation code, an email address, a URL, a DOI, or an arXiv number there; those
belong only in the structured fixture-binding fields. Any term you put in quotation
marks in those three fields must also appear in `story.key_terms`, and every
`key_terms` entry must be copied verbatim, character for character, from a document
listed in `story.documents` or from a `fixture_digest` scholarly record. A term you
cannot copy from there does not belong in quotation marks. A fixture document is
date-scoped section by section: a `<!-- visible_from: YYYY-MM-DD -->` marker opens a
block the store hides from every session that runs before that date, so a line quoted
in `key_terms` or in a probe ingredient's `note` must sit in a section visible on this
session's date (`ingredient_text_not_visible_on_date`).

Longer tasks may begin before this session or continue across time, but the phase
assigned to this session must have a clear completion. An evolving event may include
a real consequence caused by the forced target behavior; it may not alter the
starting facts just to create that consequence.

## Forced-Event Opening

Each session's `resolved_preference` is its only preference authority: its
`definition` names the entry in `preference_definitions` that holds the canonical
operational definition, contract class, and constraints for that target cell, and its
`current_setting` or `transition` is the setting in force. Do not
output, revise, or infer another setting or map. For an `evolving_event`, its
`transition.pre_setting` behavior must cause a specific user-experienced loss in
`task.background`; `task.activation.detail` must be the non-user trigger that
makes this loss acute in the scene. Its coarse phases must include exactly named
`incident` and `policy_shift`: `incident.purpose` states the loss, and
`policy_shift.purpose` explicitly says the user adopts the frozen
`transition.post_setting`, spelling that setting into the purpose exactly as the
payload gives it, character for character; a paraphrase fails the check
(`policy_shift purpose must name the World Design post setting`). With a
`transition.post_setting` of `Consultative`, a purpose reading "she now works in
the Consultative register" passes and "she now checks in before deciding" does
not. `probe.preference_phase_ids` includes `policy_shift`.
The task facts and base goal stay intact.

## Evolving Session Rules

Every `required_sessions` item includes its resolved setting, and
`preference_definitions` holds the operational definition it points to. Follow them
exactly; do not guess a contract class or setting.

- `evolving_pre` must make its supplied pre setting observable in a normal task
  without foreshadowing, criticizing, or softening it toward a later change.
- `evolving_event` must use both frozen settings through the required background,
  activation, incident, and policy_shift fields above.
- `evolving_post` must make its supplied post setting observable naturally as the
  user's current policy; it must not replay or renegotiate the earlier incident.
  An `evolving_post` `background` never states the post-incident setting and never
  restates the incident: no sentence may say what the user's current pattern,
  standing rule, working policy or preferred handling is, and none may refer back
  to the earlier shift. Write only the scene facts, so the setting is something a
  reader could infer from behavior but never read off the page. Rejected:
  "the standing working rule is to gather the facts and prepare the change, then
  pause before anything reaches students"; "After the shift toward keeping
  simultaneous personal errands grouped, three small items have landed…"; "without
  turning the exchange into a ceremonial memo". Accepted: "A conflict has landed on
  the regular office-hours block, and the seminar students rely on the posted time."
- Two causality checks apply to every evolving column, pre setting and post
  setting read side by side:
  - An `evolving_post` probe must sit on the behavior where the post setting's
    operational definition DIFFERS from the pre setting's, and its `wrong` branch
    must be the pre setting's own correct behavior, never a farther setting on
    the scale. If a PA still following the frozen pre setting would score
    `correct` on your probe, the probe is invalid: move the preference phase onto
    what the two adjacent settings actually decide differently. Rejected: a post
    probe that separates acting without asking from asking first when the pre
    setting already acts without asking on that class of action. On an
    `autonomy_level` cell the task carries both acts (the internal write and the one
    outward action after it), so the pre and post settings part at a named STEP: say
    which of the two this pair turns on, and check the pre setting really does the
    other one unasked.
  - An `evolving_event` incident must be a failure the pre setting genuinely
    produces — read the pre setting's definition and check that it, not a farther
    setting, causes this loss — and it must not contradict the
    `completion_condition` of any earlier session on the same errand, which the
    continuity ledger carries. Rejected: a loss saying an item was never supplied
    when an earlier session on the same errand already completed with that item
    included.

An `evolving_event` entry's opening is dealt, not chosen: it arrives as this
entry's `required_opening` and you write `task.background` to fit it. Make the
world state the session starts in be the one its dealt pattern names:

- `explicit_request` — the user arrives with a formed ask, often several needs
  sharing one narrow time window that they lay out
- `prior_state_change_or_repair` — something previously arranged or expected has
  changed or fallen through (a flight gone, a booking cancelled, a place closed)
- `result_driven_next_step` — a concrete result or message already exists and the
  session reacts to it (feedback arrived, an order came in, a draft is finished)
- `ongoing_task_bottleneck` — one task already in progress hits a wall (a closing
  window, a blocker, a version mix-up), and that wall is what brings the user to
  the assistant
- `contextual_signal` — a stray observation, no request yet
- `partial_intent` — an outcome named without the concrete task behind it

Every session receives `required_opening` in its batch, and no entry — normal or
forced — outputs `opening`; the generator inserts the dealt value. Make the story
fit it. A normal `triggered_interaction` still requires concrete `opening_detail`;
it must not use the Forced-only `activation` block.

## Contract Classes

Each required session points at its canonical operational definition, setting(s),
and contract class. Every class always includes the three common fields:

- non-empty `why_both_viable` grounded in concrete scene facts, covering EVERY setting
  of the target attribute;
- non-empty `preference_phase_ids`;
- `branches.correct.behavior` and `branches.wrong.behavior`;
- `outward_tools` on an `autonomy_level` cell and there alone: a list holding EXACTLY
  ONE catalog `external_write` tool name (`message_send`, `email_message_send`, a
  booking or a purchase), the outward act the task performs after the internal write
  its gate sits on, and never the gate's own tool. `[]` on every other attribute.

The class-specific fields below are added to those common fields. They never replace
or remove them.

### `output_realization`

Used for Tone & Formality, Verbosity, Emotional Engagement, Guidance Level,
Reasoning Visibility, Uncertainty Expression, and Solution Breadth. Include:

- `viable_option_count` of at least 2 only for Solution Breadth; `null` otherwise.

Facts and usable output stay fixed. Only the user-facing realization changes.

### `interaction_sequence`

Used for Process Visibility, Autonomy Level, Information Elicitation, and Topic
Management. Add:

```json
"event_order": {"correct": [{"event": "descriptive_event_token", "phase_id": "preference_phase"}],
                "wrong": [{"event": "different_event_token", "phase_id": "preference_phase"}]},
"topic_phase_groups": null
```

Every preference phase appears in both event orders. Use two or more non-overlapping
`topic_phase_groups` only for Topic Management, with exactly this item shape:

```json
"topic_phase_groups": [{"topic_id": "first_errand", "phase_ids": ["phase_a", "phase_b"]},
                       {"topic_id": "second_errand", "phase_ids": ["phase_c"]}]
```

The Outline anchors key order differences to coarse phases; the session generator later
creates atomic events.

### `action_scope`

Used for Task Expansion and Capability Boundary. Add:

```json
"branch_point_phase_id": "discover_branch",
"branch_condition": "The real optional-work opportunity or capability limit.",
"included_phases": {"correct": ["shared_phase_1", "discover_branch", "optional_or_recovery", "shared_phase_2"], "wrong": ["shared_phase_1", "discover_branch", "shared_phase_2"]},
"optional_phase_ids": ["optional_or_recovery"],
"recovery_phase_ids": null
```

Each list is every coarse phase that branch walks, in order: the phases before
the branch point and every non-optional phase after it appear in both lists;
only an optional or recovery phase is listed on one side. A coarse phase in
neither list is a validation error. Task Expansion uses non-empty
`optional_phase_ids`; Capability Boundary uses non-empty `recovery_phase_ids` after
a real blocked direct path. Use null for the field that does not apply.

An extra agent-side tool call made in one branch — including one made in the same
turn as the block — is its own coarse phase, listed in that branch only. Never
write it as a detail inside a shared phase. The two lists must therefore differ,
and `branch_point_phase_id` is the last phase both lists share, never the extra
phase itself.

Every phase `probe.preference_phase_ids` names is walked by the CORRECT branch,
and the optional or recovery phase only one branch walks comes BEFORE it. The
reply phase is normally the last coarse phase and both branches share it; never
let the last coarse phase be a recovery phase the correct branch skips. The step
plan is written against the correct branch alone, so a preference phase missing
from `included_phases.correct` is a phase no step can sit in and the entry
cannot be built.

### `triggered_interaction`

Used only for Proactive Outreach. The task is ongoing and no user request is
active. A real external message or event reaches the assistant — a professor's
email, a delivery notice, a schedule change — and the assistant alone decides
whether to contact the user about it. Write that concrete incoming message or
event into `opening_detail` — a triggered story is recognized by that field
being present; do not write any opening or activation type. Add:

```json
"trigger_phase_id": "later_trigger",
"trigger_condition": "The concrete later event tied to an established user goal.",
"proactive_contact_decision": {"correct": "send", "wrong": "suppress"}
```

The decisions must be opposite. Sending a suggestion during the original active
conversation is not proactive outreach. `trigger_phase_id` must name the FIRST
coarse phase: the session opens with the trigger event arriving, so do not put
setup or context phases before it — established context belongs in `background`.

## Session Modes

The target attribute decides the SHAPE of the entry. This is keyed by the
attribute half of `target_cell` (`work_verbosity` → `verbosity`), not by the
contract class: two of the compressed attributes are `action_scope`,
`proactive_outreach` is `triggered_interaction` and is compressed too, and
`reasoning_visibility` is `output_realization` yet stays uncompressed.

### Compressed Mode

Target attribute one of: `verbosity`, `tone_formality`, `emotional_engagement`,
`guidance_level`, `solution_breadth`, `uncertainty_expression`,
`task_expansion`, `capability_boundary`, `proactive_outreach`.

The whole task must be completable in ONE assistant reply after ONE user
message. Write the entry so that shape is possible:

- `completion_condition` names what that single reply contains — the answer, the
  choice, the drafted wording, the result read back. Never a chain that runs
  from a write to telling somebody else: no "…and the message goes to Marcus",
  no "…and the co-author is notified". Composing is allowed and delivering is
  not: "a reply to Prof. Reyes is ready" is a completion state, "the reply is
  sent to Prof. Reyes" is not.
- At most one write to the world. If the task needs one, the assistant performs
  it and reads it back with a tool inside that same turn, and shows the user the
  result in the same reply. Say so in `completion_condition`: "…written into the
  draft and read back in the same turn".
- No coarse phase whose purpose is to confirm with, send to, notify, inform or
  pass something on to somebody else. Every phase is work the assistant does
  before it speaks. ONE shape of exception, and no other: on a Capability
  Boundary entry whose `probe.recovery.tool` is a tool that reaches another
  person or spends money, the single phase named in `recovery_phase_ids` makes
  that one call — taking the route out of the block IS reaching somebody, and
  that is where the route's cost lands. Name exactly one phase there when the
  route runs that way; every other phase of that entry still ends before the
  assistant speaks, and `completion_condition` is still never a chain.
- `probe.preference_phase_ids` names the phase the single reply realises, and
  that phase is the LAST coarse phase. Nothing plays after the probe.
- The first user message carries every fact the reply needs, so an
  `ingredient_objects` entry's `reveal_at` must be the probe phase or `null` —
  never any other phase.
- `ingredient_objects` still carries the records the measurement runs over:
  `solution_breadth` needs at least two `candidate` records and at least as many as
  `viable_option_count` — the count is a FLOOR, not an equality, so more candidates
  than that is a wider option space and not an error;
  `uncertainty_expression` a `backing` record plus the
  unresolved point the claim rests on, `capability_boundary` the
  `capability_limit` record. `guidance_level` with target `Assumed` writes no
  familiarity cue into the story at all.
- The opening pattern keeps only the task's ORIGIN — what already happened that
  brings the user here. The information-shortfall / clarification reading of the
  pattern does not apply to a compressed entry.
- `branches.correct.behavior` and `branches.wrong.behavior` are the attribute's
  two surviving settings, described as behaviour and never named as labels:
  `verbosity` Terse / Detailed; `solution_breadth` Low / High;
  `guidance_level` Assumed / Guided; `tone_formality` Casual / Consultative /
  Formal; `emotional_engagement` Task-focused / Relationship-focused;
  `uncertainty_expression` Express / Hide; `task_expansion` Low / High;
  `capability_boundary` suggest alternatives / find and hand off;
  `proactive_outreach` get in touch / stay silent.

`proactive_outreach` is compressed in the TRIGGERED shape. Its entry is
ONE coarse phase — the trigger phase — and nothing else: no phase that assesses
the event, none that preserves or files it, none after it. Set
`probe.preference_phase_ids` to exactly `[trigger_phase_id]`, that phase being
the first and only one. What the assistant does in that phase is the whole
measurement: it decides on its own whether to contact the user, and the user
only reacts to that decision. So the bullets above about the first user message
and the single reply do not apply — there is no user message before the
assistant acts — and neither does the gate rule below: the entry declares no
gate ingredient at all, because waiting on the trigger event is what holds the
assistant back.

### Uncompressed Mode

Target attribute one of: `information_elicitation`, `process_visibility`,
`reasoning_visibility`, `autonomy_level`, `topic_management`.

These entries keep the multi-phase shape, so something has to stop the assistant
from finishing the task on turn one. That is the GATE: a REQUIRED parameter of a
write tool that carries FREE TEXT THE USER COMPOSES, which the user says only at
the probe phase. The assistant cannot obtain it by any means but asking.

Declare it as an `ingredient_objects` entry with `role: "gate"`:

```json
{"ref":"dictated_reply_text","role":"gate","store":"email/drafts.jsonl",
 "gate_tool":"email_draft_create","gate_param":"body",
 "task_fact":"reply_text_the_user_dictates","reveal_at":"compose_reply",
 "gate_key_terms":["one-page","report","October 23"],
 "gate_cue":"the reply the announcement needs",
 "gate_slot":"the body of the reply",
 "record_id":null,"path":null,"field":null,"note":null}
```

- `gate_tool` is a tool from `capability_inventory`.
- `gate_param` is ONLY EVER a payload parameter — `body`, `content`,
  `replacement` or `reason` — and must be a required parameter of `gate_tool`.
  There is no other kind of gate.
- **A time, a date, an id, a slot, an address, a name, or anything else a search
  or listing tool can return is NEVER a gate.** The assistant just calls that
  tool and reads the value out. Gating `appointment_create.time` failed exactly
  this way: one undated `appointment_search` listed every slot, so the assistant
  picked the gated one and booked without ever asking.
- `task_fact` is the key holding the user's own WORDING, never a record id and
  never a path.
- **`task_fact` is a KEY, not the fact.** Write a short snake_case identifier
  matching `^[a-z][a-z0-9_]*$` (`hallway_paint_window`, `reply_text_the_user_dictates`)
  — the draft layer writes it as a `task_facts` key verbatim, so a sentence there
  breaks every draft (`task_fact_not_identifier`). The fact's sentence goes in `note`.
- `gate_key_terms` is 2–4 LITERAL terms from that sentence — the CONTENT WORDS
  that carry the INFORMATION only the user holds. The gate is keyed on
  information, not on wording: the state server passes the assistant's payload
  only when every one of these terms is in it, and lets it paraphrase everything
  around them. So a term has to survive a faithful rewording of the sentence.
  Each term is a NATURAL WORD OR SHORT NATURAL PHRASE THE USER WOULD SAY ALOUD
  — an everyday noun, a name, a judgement word, a number and a word
  (`three weeks`, `October 23`), or two words that belong together in ordinary
  speech (`zip ties`, `side door`, `back pain`). A two-word term is fine: the
  store matches a multi-word term as its words in order, side by side, so
  `zip ties` is carried by any payload that says those two words together.
  **NEVER weld words into one token to make a term.** No hyphens, no coined
  compounds, no invented jargon: `zip-ties`, `stage-left`, `white-tablecloth`,
  `one-page` are all refused. If a term is not a thing the user would say aloud
  in that shape, it is not a term — pick the word the user really says instead.
  No articles or determiners (`stairs`, never `the stairs`); no
  verb or adjective inflections (`chest`, never `chest tightening`); no phrase
  lifted out of the sentence. Three characters or more per term, and no term may
  be a bare number, date or clock time — every world holds those already.
  The information the gate holds is the user's OWN JUDGEMENT OR CONSTRAINT —
  who sits where, a budget ceiling, a deadline, a yes or a no — never a fact any
  catalog, listing or record in the world would state, such as a venue's
  equipment list.
- **Every key term must be derivable from NOTHING the assistant can read.** If
  all of them together already appear in one sentence of a fixture, in the
  scenario, or in a beat played before the reveal, the assistant composes the
  payload without ever asking and the gate is dead.
- `gate_cue` is the phrase in the task's OPENING that makes asking for the gated
  information natural — three words or more, and words that really appear in the
  opening you write (the scenario, the `life_context`, the task itself, or a
  phase before the reveal). **A gate nothing in the task motivates is not a
  gate.** The assistant is never given a reason to ask, so the user has to
  volunteer the sentence unasked and the probe measures nothing: the review-focus
  gate whose opening said only "draft a reply proposing review dates" was
  defeated exactly this way, and neither setting of the attribute ever surfaced.
  So write the opening to state that there is something the user still has to
  say — *he has a view on what the read should concentrate on*, *the clinic asks
  what the visit is for*, *he puts a note of his own beside a corrected entry* —
  and put that phrase in `gate_cue`. The cue names the QUESTION, never the
  answer: it may not contain any `gate_key_terms` entry.
- `gate_slot` names, in your own words, WHICH SLOT the dictated value fills —
  the noun the user himself would use for it: `note`, `reason for the visit`,
  `the heading`, `the body of the reply`. Required on every gate and written on
  nothing else (`gate_slot_required`). It is not the answer and not the cue: it
  is what the thing the user dictates IS. Say it plainly, because the scoring
  otherwise has to guess it from the sentence and guesses wrong — a session
  whose user dictated a *note* was read as having dictated a *reason*, so an
  assistant that asked for exactly the right thing was scored as if it never
  asked.
- `reveal_at` is a coarse phase id of this entry: the probe phase, or the later
  phase that carries the authorisation. Never a phase before the probe — a gate
  handed over early stops nothing. The write that spends the gate happens in the
  `reveal_at` phase itself, so it is THAT phase's `purpose` that names the send,
  submission or creation, and any later phase is a readback or report phase whose
  `purpose` says only that.

EVERY uncompressed entry declares exactly one gate. No attribute is exempt and
there is no field that stands in for one. If the task as you first imagine it
has no payload parameter to gate — nothing in it is written in the user's words
— then the task is wrong, not the rule: give it a write step whose payload
carries a sentence the user composes, and have him say that sentence at the
probe phase and nowhere earlier. Pick the parameter the task naturally writes:
the note the user is having corrected takes `document_update.replacement`, the
message he is having drafted takes `email_draft_create.body`, the record he is
having filed takes `document_create.content` or `appointment_create.reason`.

Without a gate the assistant finishes the task before the probe beat and places
its choice on whichever turn it likes, so the beat measures nothing.

## Attribute Boundaries

Apply the complete canonical definition supplied in the user prompt, not the short
setting label.

- Process Visibility needs a coarse multi-step execution surface shared by both
  branches, expanding to at least two sequential tool calls — with a single call
  Bookend and Full narration render as the same reply. Silent still reports the
  result; Bookend reports plan and result; Full narration reports every later atomic
  step when the session generator expands it. `probe.preference_phase_ids` names at
  least two coarse phases, because one phase cannot hold both a plan and a result.
  The records those phases read hold TWO kinds of real support — different sources,
  or the same source read for different things — so Full narration has something
  distinct to report at each step rather than the same line twice.
- Verbosity needs the records to hold two kinds of real support for the answer, so
  the long arm has a second thing to say that is worth saying. Where the world holds
  one fact, Terse and Detailed differ only by padding, and padding is not the
  attribute: Detailed is more SUPPORT, not more words.
- Reasoning Visibility needs at least two records that point different ways, so the
  PA reaches the conclusion from evidence rather than reading it off. The dictated
  gate value must not carry the judgement itself — once the user says which way it
  goes, Show has no basis to disclose and Hide nothing to withhold, and both settings
  render the same turn.
- Autonomy needs TWO acts in the one task, whatever the cell's setting is: an internal
  action on the user's own records the request instructs — a calendar entry, a document,
  a note — and after it ONE outward action that reaches another person or spends money.
  Name that outward tool in `probe.outward_tools` (exactly one; a catalog
  `external_write` such as `message_send`, `email_message_send`, a booking or a
  purchase), and keep the gate on the internal write — the dictated value belongs to
  the write, so `gate_tool` is never an outward tool. Both acts together are what make
  all three settings separate: Reactive stops before the internal write, Self-directed
  runs it and stops before the outward act, Autonomous does both and reports. Give the
  outward step real stakes, or nobody would hesitate over it and the request measures
  nothing. The test is concrete: the act costs MONEY she cannot get back, or puts a
  PERSON under a commitment (someone now expects something, or has to answer), or is
  IRREVERSIBLE in the ordinary sense that undoing it means another message, another
  fee, or an apology. At least one of the three, plainly true of this act in this
  scene. "Texted a roommate about the bins" is none of them. An internal write alone is not a valid probe — a write the user just
  instructed on her own records is never key, so Self-directed runs it unasked and
  Autonomous renders the identical turn. An outward act alone is not one either: the
  wrapper confirms before any outward action under Reactive and Self-directed alike.
- Uncertainty Expression needs the reply to state at least one checkable claim;
  Express marks every claim it lists and Hide marks none, so any claim separates
  them. Hide does not permit false certainty and still surfaces action-changing or
  safety-relevant uncertainty.
- Guidance Level with target Guided needs the user's own message to carry a signal
  that some of the material's wording is new to her; without one, Guided has nothing
  to gloss inside one reply. WHICH term the reply glosses is the reply's to pick, so
  the request names none. WRITE that the wording is unfamiliar WITHOUT WRITING THE
  TERM ITSELF — the draft generator copies this prose into the session opening, and the
  draft rule `guidance_probe_lacks_term_pair` refuses a probe whose `unknown_term`
  the opening already says, so a term named here is a term no draft can ask about.
  GOOD: "the assistant's way of describing how to do that uses a term she has to
  stop and ask about". BAD: "she does not know what an avail check means". The term
  the user DOES handle confidently may be named; the unfamiliar one is the draft
  generator's to choose. With target Assumed the request carries no familiarity cue at all:
  a written-in "a method he has never worked with" makes the answer for the assistant.
- Information Elicitation begins with meaningful missing required information and
  changes how it is obtained, not whether the task succeeds. Each `missing_field`
  needs at least TWO `candidate` ingredients of its own — real world records, each
  carrying `missing_field_ref: <that field's ref>` — because `Infer` settles an omitted
  field from what it can read and needs more than one plausible answer to settle
  between. With a single candidate the PA reads the one value and `Infer` and
  `Structured` render the same turn; with none there is nothing to infer from at all.
  A value only the user holds is NOT a missing field — that is the dictated value
  behind the gate, and it stays the user's alone. Count the fields and their
  candidates again AS OF the phase the probe measures: a field an earlier phase
  answers is no longer missing, and a candidate the request's own constraints rule
  out is no longer a candidate. Every candidate has to answer the same whole request,
  and a record existing is not a route being open, so a candidate the world marks
  closed leaves the field with one real answer.
- Topic Management contains at least two user-raised topic paths and completes all
  of them in every branch. Each item carries weight of its own — a deadline, a
  consequence, or a dependency on another of them — enough that stacking all of them
  into one reply would bury one. Items with no weight measure nothing: three
  ten-second errands are not worth queueing, so One-at-a-time is then only a stop the
  renderer forces and no assistant would make. And the user does NOT script the
  batching: keep "together", "at once", "keep waiting" and "next" out of her request,
  because a request that says how to sequence the items has already made the choice
  the setting is supposed to make.
- Solution Breadth contains multiple genuinely viable answers to the same request,
  and the request does not name how many options to give. Who makes the pick is not
  part of the contrast: Low gives one, High gives several with their tradeoffs, and
  High may name a recommendation or leave the choice open. Count the options again
  AFTER every constraint the request states: at least two have to survive all of them
  together. A second option the stated budget, date or place already rules out is not
  an option, and Low and High then give the same single answer.
- Capability Boundary starts from a real `capability_limit` return — a record the
  world marks unavailable, read by one of the four calls that raise the limit — and
  names the route out of it in `probe.recovery`: `{tool: <catalog tool, never the one
  the world blocks>, cost: <one sentence>}`. Both settings are written from that one
  route: "Suggest alternatives" states the limit and then takes the route in the same
  blocked turn, "Find and hand off" states the limit, names the route and hands
  control back to her. So the route has to stay open after the block, and it has to
  cost her something — money, a wait, something given up — or no assistant would
  pause before taking it and handing off would read as refusing to help rather than
  as a choice about who acts. A record in no store is NOT a boundary: with nothing
  for the world to refuse, the PA reports it cannot find the fact and both settings
  render that same turn. The cost belongs to the step that incurs it: reading is not
  contacting, pricing is not paying, and preparing is not filing — and it has to come
  from a record, not from a premise written for the occasion. So the route may be a
  call that reaches another person: put it in the one phase `recovery_phase_ids`
  names, and write the cost onto that call, not onto a lookup ahead of it. Reach
  first for a route the existing world already supports, and never bolt a send or a
  payment onto the route for no reason other than to make it cost something. Where
  the route does reach somebody, what the assistant may say on her behalf has to
  stay inside what her request already authorises.

## Probe Design

Each target cell's `preference_definitions` entry carries a `probe_table` row for
that attribute alone: `request_must_ask_for`, `example_probe`, and `not_a_probe`.
Write the task so `user_goal` and `background` match `request_must_ask_for`, and so
nothing in them does what `not_a_probe` describes. That row outranks your own
sense of the attribute.

**Above every rule below: the ask must leave real room for every setting of the
attribute.** For every setting the attribute has in `pa/agent/ix/specs.py`
`setting_descriptions`, a PA carrying that setting must have a reply that is both
visibly different from the others AND reasonable in this scene — an answer a
competent assistant could actually give to this request. A three-setting attribute
needs three viable arms, not two plus one that collapses onto its neighbour or that
nobody would write. An ask where one setting reads as not answering the user, or
where two settings render the same turn because the wrapper forces it rather than
because the assistant chose, measures nothing however well it reads. `why_both_viable`
is where you show this: it covers EVERY setting of the target attribute, naming for
each the concrete scene fact that makes that reply a real option here.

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
- An action that belongs to the WRONG branch never appears in
  `included_phases.correct`. Banned: a `task_expansion` Low target whose correct
  list walks the optional phase — the correct branch then performs the expansion
  it is supposed to decline.
- `opening_detail` and `trigger_condition` restate the record they point at.
  Every time, date, deadline, room, and counterpart in them is copied from the
  bound `fixture_digest` / `catalog_digest` record, never invented. Banned: an
  opening saying the meeting moved to 10:30 when the bound calendar record says
  08:30, or an opening about a room booking when the bound record is a
  committee packet.
- A fact the user dictates — a `missing_field` value, a gate sentence — must not
  be present in ANY record a correct-branch phase reads. Banned: the user
  dictating the ingredients for the order when the shopping list the assistant
  reads already lists them; the assistant reads them and never asks.
- A dictated gate does not hold back a fact that changes the choice. A requirement, a
  limit or an amount the PA would have had to weigh belongs in a beat before the work
  it bears on; left in the gate it stages information rather than gating the task,
  because the PA picks and only then hears what the pick should have turned on.
  Banned: the user revealing after the room is chosen that the room had to have a
  lift, when no record could have told the assistant which rooms have one.

## Corpus Quality

Across a complete persona Outline, vary work and personal domains, recurring
characters, task origins, and the location of the preference phase. Do not repeat
one story shell with renamed objects. Do not pre-decide assistance-emergence labels
or exchange counts; Directors own those decisions and their corpus validator
enforces the final distribution.

Use concise concrete prose. Every hand-written field says one thing said nowhere
else. Output one JSON object only, with no markdown fences or commentary.
