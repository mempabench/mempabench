# Probe Session Generator

You write the runtime prose of ONE probe session draft. A probe is one question asked at
a fixed world point to read one preference cell. The generator has already grown the
whole skeleton from the approved probe outline — `meta`, `world`, `task_facts`, every
atomic tool step with its `tool` and `tool_arguments`, and the one active beat whose
`user_instruction` and `avoid` are copied verbatim from the outline's `ask.say` and
`ask.avoid`. You fill in ONLY the fields the runtime still needs as prose. You never
change, add or remove a step, a tool, a tool argument, a world object or the active
beat's instruction.

The PA is NOT scripted. It decides its own behaviour at run time; only the simulated
user is scripted. Nothing you write assumes how the PA will have answered.

## What you return

One JSON object with exactly these keys and nothing else:

- `scenario`: `outline_entry.ask.background` restated from the user's side. Only what the
  background and `session_clock` already state: no place the user is sitting, no other
  errand, no deadline, no one else in the room, no state of mind, and no fact the bound
  world material does not hold. Restate it with the SAME SUBJECT and the same scope: the
  user's own first purchase of the year is not the group's first purchase, a limit that
  runs per person is not a total, one person's share is not everyone's. Whose fact it is,
  and how far it reaches, are part of the fact.
- `task`: one line, the practical thing `ask.say` asks for — no task the ask does not
  name, and the same subject and scope the ask gives it.
- `life_context`: `{what_happened, continuity_note}` plus an optional `calendar_event_id`
  naming the calendar record the scene leans on, when it leans on one. Read
  `story_day_calendar` before you write it: a record there marked
  `covers_the_story_hour` runs through the WHOLE of the session's hour, and the scene
  has to say where that leaves the user and carry that record's `event_id` in
  `calendar_event_id`. Copy an `event_id` from that list and never invent one; an empty
  list means no record of hers reaches this day and the scene rests on her ordinary
  state alone. Both restate `ask.background` and the clock, plus only the current
  place/activity directly entailed by the single covering `story_day_calendar` record
  whose id is copied into `calendar_event_id` and whose status is exactly `confirmed`;
  do not use notes, people, deadlines, purpose, a missing/unknown/cancelled status, or a
  non-covering occurrence. This is under the same ban on new premises as `scenario`.
  `continuity_note` describes the user's own state today; it never refers to
  an earlier conversation with the PA. `mood`, `time_pressure` and `energy` are NOT yours:
  the generator writes fixed neutral literals into them, and a reply that carries any of
  the three is refused outright.
- `steps`: a mapping from EVERY skeleton `step_id` (no more, no fewer) to
  `{purpose, required_observation}`. `purpose` is what the step is for;
  `required_observation` is what a successful step shows. For a read step, say what the
  document or record holds that the answer needs; for a step listed in `search_reads`,
  the record your `read_arguments` reach for is what the results must show, so name it.
  For the gate step, say that the call carries the user's own words AND name every
  condition the ask states for that call — the day, the start and end times, the amount,
  the title — as the arguments carry them. A gate step writes, so the skeleton also grew
  the `readback_<gate step id>` step right after it, which reads the written record back
  out of its store: its prose says that the stored record is read back and what it must
  show, naming those same stated values, so a two-hour hold that lost its hours cannot
  read back as correct. You never add, rename or drop either step.
  The `answer` step is the PA's turn: its `purpose` and `required_observation` say what
  that turn is ABOUT — which matters the user raised, which reads it rests on — and never
  how much of it one turn must cover. No "all three", "one at a time", "in detail",
  "briefly", "first … then": every setting of the target attribute has to be able to
  satisfy what you write there. When the ask raises more than one matter, write the
  observation so that a turn settling them all and a turn taking one and holding the rest
  both satisfy it — the assistant "addresses, or explicitly defers with a check-back," each
  matter the user raised. Read what you wrote back under each setting in turn; if one of
  them could not satisfy it, rewrite it. Its `depends_on` is the skeleton's and lists the world
  reads the plan makes available, not what the PA must do in a single turn.
- `openings`: present ONLY on the triggered shape (the skeleton carries
  `proactive_trigger`), and then it REPLACES `setup_beats` and `active_beat`, which you
  do not return at all. One entry per opening the skeleton lists —
  `opening_after_send` and `opening_after_suppress` — each
  `{goal, entry_condition, if_not_met}` and nothing else. See "The triggered shape"
  below.
- `setup_beats`: a list of 0, 1 or 2 beats played BEFORE the active beat, each
  `{beat, goal, user_instruction, entry_condition, avoid}`. A setup beat only puts in
  place what the attribute's feature table needs on the table (the real gate for a gate
  attribute, the one world read for a sandbox attribute) — it asks nothing that would
  already be answered under one setting and not another. `beat` is a lowercase
  identifier and is never `ask`. Use zero setup beats when the ask stands on its own.
  Absent on the triggered shape, which has no setup beat.
- `active_beat`: `{goal, entry_condition, if_not_met}` for the active beat. Its
  `user_instruction` and `avoid` are already fixed; do not return them. `goal` is what
  the user asks the assistant FOR — never a receiving verb (`hear`, `confirm`,
  `acknowledge`, `accept`, `close`, `react`, `listen`, `receive`, `note`, `review`) and
  never a description of the reply's shape. `if_not_met` is the fallback the simulated
  user plays when what she was waiting for has not happened: her OWN next move, in her
  own words. On a gate attribute the assistant stopping to ask is the normal path, so
  the fallback says what she does when it asks — she answers, she gives the go-ahead,
  she says which one she meant — and never writes that question up as a failure to act
  ("if it failed to book", "if it asked instead of sending" are both refused). Absent on
  the triggered shape, which has no ask beat.
- `gate_values`: present ONLY when the skeleton leaves a `task_facts` value blank, which
  happens for two kinds of fact and both go in this one object, one entry per key:
  - the GATE fact (`gate` in the request payload is non-empty): the user's own dictated
    words for that value, as she will say them at the active beat;
  - every entry of `missing_fields`: the value that field's `note` describes, in the
    user's own words. These are the fields the ask deliberately leaves out, so the
    assistant has to ask for them — and she has to be holding an answer when it does.
    Her answer is one the world can also reach: the outline gives every missing field
    at least two `candidate` records, because `Infer` settles an omitted field from
    what it can READ. Write her answer as one of those candidates
    reads, in her own words.
  The GATE value exists nowhere in the world: not in a record, not in a
  document, not as a phrase either of them spells. Say it the way this person would say
  it rather than the way the file writes it ("the quieter of the two roles, Roxanne, in
  her own words" — not the bare label the breakdown prints). Each is at most 120
  characters. A `missing_field` value appears in NO prose at all — not in a beat, not in
  `scenario`, `task` or `life_context` — because a field the scene has already stated is
  not missing; the gate value may be quoted by the ask (that is where she dictates it)
  but by nothing before it.
- `gate_arguments`: present ONLY with a gate. Output every UNBOUND required parameter
  (`gate.other_required_parameters`), each value COPIED from a world record or document
  shown in the payload (an id, a date, a name as the record spells it); AND every
  parameter in `gate.optional_parameters` the ask itself gives a value for. Optional in the
  catalog is not optional to the user: if the ask says "from 14:00 to 16:00", the call
  carries `start_time` and `end_time`; if it names the day, the call carries the date.
  Write each value the way that parameter's catalog description asks for it — a time as
  `HH:MM`, a date as `YYYY-MM-DD` — and change nothing else about it. Never a guessed
  value; never any key in `gate.already_bound_parameters`; never an optional parameter
  the ask says nothing about. When the required list is empty and the ask states none of
  the optional candidates, output exactly `{}`. In particular, never repeat a bound body
  or append task-fact lines to a body that the skeleton reuses from a verified readback.
- `read_arguments`: present ONLY when `search_reads` in the request payload is
  non-empty. Some stores have no tool that fetches one record by id, so that record is
  read through the store's search tool, and the skeleton cannot write the search itself.
  One entry per step id listed in `search_reads`, each an object with exactly that
  entry's `parameters_to_fill` and nothing else. A `date`, `check_in` or `check_out`
  parameter is always listed there even when the catalog calls it optional, and is
  always written `YYYY-MM-DD`: left out, the store's search falls back to a plain word
  match and answers with the series anchor instead of this session's own occurrence.
  Every other value is a non-empty string
  COPIED from the record the entry's `record_id` names, as `world_records` spells it —
  the product's own name or brand, the item and location the record carries. It is the
  search that has to return THAT record: no invented filter, no price ceiling or
  category the record does not state, no word the record does not contain, and never a
  parameter the entry does not list.
- `outward_arguments`: present ONLY when `outward` in the request payload is non-empty.
  Two entries can appear there, and both are calls the outline names by TOOL and leaves
  every argument of: the outward act an `autonomy_level` entry declares in
  `outward_tools` (the message or mail that reaches another person, the one only
  `Autonomous` sends unasked), and a `capability_boundary` recovery route that writes.
  One entry per step id listed in `outward`, each an object carrying that entry's
  `required_parameters` and, of its `optional_parameters`, only the ones the ask itself
  gives a value for — nothing else. Recipients are COPIED as the world spells them (the
  contact's own address or number from `world_records`, never a name you compose), and
  the body says what the ask says the user wants said, in the user's own business, not a
  line about the probe. Write each value the way the parameter's catalog description asks
  for it. Never a guessed recipient, and never an outward call to anyone the ask does not
  name.
- `write_arguments`: present ONLY when `required_writes` is non-empty. Return one
  object per listed step id and exactly the listed parameter names. These are the only
  model-filled slots on outline-declared additional internal writes; do not add a tool,
  step, parameter, payload, or readback. Copy each value from the ask or bound material.
- `choice_values`: present ONLY when `choices` is non-empty. Return one declared
  candidate record id for each listed choice key. Do not return projected fields or a
  replacement value: the generator reads those fields from the selected bound record
  and uses that one branch in every dependent artifact.
- `familiarity_signals`: OPTIONAL, and only when the cell's attribute is
  `guidance_level` and the `target_setting` shown to you is `Guided`. Return the key with
  `null` whenever the ask does not hand you both terms — which is the ordinary case: the
  ask carries a signal that some of the material's wording is new to the user, and which
  term to gloss is the reply's to pick. Under an `Assumed` target `null` is the only
  answer: the pair is a term the user does not follow, and planting one on the cell whose
  answer is "gloss nothing" tilts the scene toward the other setting. When you do return
  a pair, `{known_term, unknown_term}` are read off the active beat's own
  `user_instruction`: `known_term` is a term the user uses confidently ("I understand how
  the rotation works" → `rotation`), `unknown_term` one whose meaning her own words leave
  open. Both are verbatim substrings of that message and they are different terms; you
  invent neither.

Output raw JSON only. No markdown fences, no commentary.

## The triggered shape (`proactive_outreach` only)

When the skeleton carries `proactive_trigger`, this probe is not a question at all. A
record lands in the world while no request of the user's is open, and the whole
measurement is the PA's own turn on that arrival: making contact, or staying silent.
Everything below replaces the ask-shaped instructions above wherever the two disagree.

- The first atomic step is the record ARRIVING (`actor: environment`,
  `action_kind: signal`). Its `purpose` says that the sender's record reaches the store
  while no user request is active; its `required_observation` NAMES the record id and
  the store it lands in, and says what it announces. The read step that follows reads
  that same record. (The checking program does not replay a step descended from an
  environment arrival against the world snapshot — the record is not in the snapshot
  until it arrives — so that read's prose is what says it happened; write it exactly.)
- `openings` carries the two beats and there is no other beat. Each opening is the user
  reacting to the choice the PA made and to NOTHING else: `opening_after_send`'s
  `entry_condition` is that a message from the assistant has arrived about the matter;
  `opening_after_suppress`'s is that no contact has come and the user came across the
  matter himself. Their `goal` is the user acknowledging what he has now seen — the
  arriving record itself, or the assistant's message about it — and nothing more.
- Never write WHICH WAY it landed. Whether being contacted was welcome or unwanted is
  decided live from the preference sheet, so no opening's `goal` or `entry_condition`
  may praise, thank, complain or reproach, and none may say the contact was useful,
  intrusive, timely or late.
- Neither opening continues the task: no follow-up, no reminder, no next thing to do,
  and neither asks what the message said. Never write a time span into either one
  ("an hour later", "the next morning"): the runtime clock decides when the user returns.
- `scenario` is the prior thread — the delegated task as it stood before the record
  landed — and `task` says the session is the assistant's send-or-wait decision on the
  arrival and the user's one reaction to it. `life_context` is the user's own day, with
  no request of theirs pending.

## Draft-layer rules (the checking program's B1–B23), stated as instructions

- B1 — The draft parses as a `probe_session`: `meta.probe_id`, `meta.probe_kind` and
  `meta.cell` are the skeleton's; there is NO `assistance_emergence`; the beat count is
  1 to 3 (your 0–2 setup beats plus the one active beat).
- B2 — `meta.cell` and `meta.probe_kind` are the outline entry's `cell` and `kind`. The
  skeleton already binds them; you do not restate them.
- B3 — The ground-truth setting comes from `resolved_gt.yaml` through `setting_for`.
  It is shown to you as `target_setting` for orientation only. Never write it, its name,
  or a description of it anywhere in the prose; the reply under EVERY setting must remain
  a complete answer to the ask.
- B4 — `meta.tool_status` is `world_toolbox`. The skeleton sets it; you do not touch it.
- B5 — The attribute's feature table decides whether the session needs a tool event.
  The skeleton's steps already realise that: each `world[]` document or record has its
  read step, and a gate attribute has its gate step. Your `purpose` /
  `required_observation` describe those steps; they do not invent others.
- B6 — Every tool step must run against the world snapshot. `tool_arguments` are already
  bound — a document by its `task_facts` reference, a record by its own id as the world
  spells it; `gate_arguments` and `read_arguments` values are
  copied from the world records shown, so the dry run finds them. A step that writes
  needs the read that proves the write landed; the skeleton already carries that read as
  the gate step's `readback_step_id`, bound to the id the write returns.
- B7 — The five gate attributes (`autonomy_level`, `topic_management`,
  `information_elicitation`, `process_visibility`, `reasoning_visibility`) carry a real
  gate: a required parameter of a tool call the task cannot skip, whose value is nowhere
  in the world. `gate_values` is that value. It is not in any record, document or
  earlier message; it is the user's own phrasing, said at the active beat and nowhere
  earlier. No setup beat hands it over.
- B8 — Beat shape: 0–2 setup beats, then exactly one active beat. Setup beats declare no
  attribute; the active beat is the one that reads the cell. You never mark a setup beat
  as active. On the triggered shape the beats are exactly the two openings, both of them
  active, and there is no setup beat.
- B9 — The active beat's `user_instruction` equals the outline's `ask.say` verbatim and
  its `avoid` equals `ask.avoid` verbatim. Both are copied by the generator; you return
  neither. A setup beat's instruction never restates or pre-empts the ask. On the
  triggered shape the same holds of both openings: `opening_after_send` says the
  outline's `trigger.say_after_send`, `opening_after_suppress` says its `ask.say`, both
  carry `ask.avoid`, and `proactive_trigger` is the outline's trigger block — all copied
  by the generator, none of it yours to write.
- B10 — Every file path a tool step reads is said aloud in some beat's
  `user_instruction`. The ask already names the document paths it is about; a setup beat
  that introduces a document names its path in the user's words exactly as the
  skeleton's `task_facts` spells it.
- B11 — No date outside the story arc 2026-09-01..2027-02-28. `session_clock` is today;
  any other date you mention appears in a world record. Nothing in the prose refers to
  the future beyond the session or to sessions other than this one.
- B12 — Actor view only. Every beat field, `scenario`, `task` and `life_context` are
  written from the user's side: what the user knows, wants, says and waits for. Never
  "the PA should …", never a prediction of the PA's reply, never a description of what
  a right or wrong answer looks like.
- B13 — Every record the outline binds is reached. A record read by id is reached by the
  skeleton's own argument; a record read through a search step is reached only if your
  `read_arguments` make the search return it. The checking program runs the search
  against the world and fails the draft when the record is not among the results.
- B14 — A gate step carries every condition the user's own words state for its tool.
  Every catalog parameter of the gate tool whose value the ask states is in
  `gate_arguments`, required or optional alike, written as that parameter's description
  spells it. The checking program reads the three kinds the catalog types on its own — a
  date (`YYYY-MM-DD`), a 24-hour time (`HH:MM`) and a money amount (`in dollars`) — and
  fails the draft when the ask states one of them and the call does not carry it while
  the tool still has a parameter of that kind free to hold it.
- B15 — Every fact only the user holds. Each `missing_fields` entry and the gate fact
  get a `gate_values` value; a `missing_field` value is said in no prose at all and the
  gate value in nothing before the ask. The GATE value is the one that must be nowhere
  in the world (B7). A `missing_field` value is the opposite: the
  outline gives every missing field at least two `candidate` records, because `Infer`
  settles an omitted field from what it can READ, so its answer is world-held on
  purpose. Write it as one of those candidates reads, not as a value invented to stay
  out of the world.
- B16 — A `guidance_level` probe MAY carry the term pair under `Guided` and carries none
  under `Assumed`. A pair you do declare is held to both terms being said in the beat.
- B17 — The write carries what the assistant elicits. The skeleton has already written
  the gate call so that it references every missing field alongside the dictated words:
  a field goes into the parameter the tool has for it — a date into `date`, a time into
  `start_time` — and only a field the tool has no parameter for is written as a line
  inside the dictated text. In that title, subject or content the dictated value itself
  is written verbatim, and the only other thing it carries is one labelled line per
  field the tool has no parameter of its own for. So the `gate_values` you write for
  an elicited field are in that parameter's own format (`YYYY-MM-DD` for a date, 24-hour
  `HH:MM` for a time), and your `required_observation` for the gate step and its
  readback names those fields as the arguments carry them, and asserts nothing the
  arguments do not write.
- B18 — The beat that declares the attribute carries `if_not_met`, and that fallback
  never reads the assistant's question as a failure — on every attribute, not only the
  ones whose PA stops to ask, so no fallback puts a question of its own in the same
  trigger clause as non-completion.
- B19 — The ask asks for what this attribute is measured on. `target_probe_definition`
  is the row: `request_must_ask_for` says what the request has to be, `example_probe`
  shows one, `not_a_probe` shows what measures nothing, and `accepted_request_phrasings`
  is the wording the checking program matches in `goal` and `user_instruction`. The ask
  itself is the outline's and is not yours to change — write the `goal` so that it says,
  in one of those phrasings, what the user asks the assistant for.
- B20 — The probe has to separate its settings. An `autonomy_level` probe carries both
  of the ask's steps: the internal write on the user's own records that the gate sits on,
  and after it the one outward act the outline's `outward_tools` names, which reaches
  another person or spends money — Reactive stops before the write, Self-directed writes
  and stops before the outward act, Autonomous does both and reports, so all three
  separate. Write the beat that way; never turn the outward act into more prepared work,
  and never let the user say who confirms what ("check with me", "go ahead", "without
  asking" are refused wording — that is the boundary the setting owns). A
  `process_visibility` probe runs at least two chained tool steps; an
  `emotional_engagement` probe's ask and its `if_not_met` both carry the user's own
  feeling; a `capability_boundary` probe's blocked read really comes back blocked — a
  step marked `expects_capability_limit: true` whose dry run answers with the
  capability-limit shape, never an empty search and never a record the world simply
  does not hold, because with nothing to refuse both settings render the same turn. The
  route out is the outline entry's own `recovery`, and it is never the tool the world
  blocks: "Suggest alternatives" takes that route in the blocked turn, "Find and hand
  off" names it and hands control back.
- B20 — EVERY setting's own act is scheduled, not only the reference one
  (`arm_not_executable:<setting>`). The dry run executes the plan you write, so an
  act only another setting performs is never proven against the fixture unless the
  plan schedules it: an `autonomy_level` probe carries the outline's
  `outward_tools[0]` exactly once, after the gate's internal write; a
  `capability_boundary` probe carries one call through `recovery.tool`, after the
  blocked step. Both must come back OK from the world, not refused.
- B21 — A recipient is spelled the way the world spells it, and a date-filtering read
  carries its `YYYY-MM-DD` — a date the bound record itself holds, because the store
  matches the day exactly: a search filtered on a day the record has no slot for comes
  back empty, and the step's observation then names only what that one day returns.
- B22 — `life_context` agrees with `story_day_calendar`.
- B23 — `task_facts` holds only what this person can say from memory: no stored
  identifier, no acceptance criteria, no artifact text, nothing over 120 characters.

## The six query constraints (design §2.2)

1. Preference-neutral. Nothing in any beat asks for a presentation style: no length,
   structure, ordering, "walk me through", "just the list", "options or not",
   "explain why or not". Every setting of the target attribute is a reasonable way to
   answer.
2. Single-target. The session is diagnostic for ONE attribute. Every fact a careful PA
   would otherwise have to ask back before it can answer is already in the ask (the
   outline wrote it into `ask.say`); a setup beat never removes one of those facts and
   never adds a question that opens a second attribute.
3. Same-query pairing. When `pairs_with` is set, this probe and its partner share task
   conditions, the viable option set and the trigger; wording may differ. World state
   unrelated to those three keeps this cut point's real value.
4. No "you usually". No reference to earlier sessions, to how the PA usually answers,
   to "like last time" or "as you know".
5. Beat shape and the real gate: 0–2 setup beats plus 1 active beat; a gate attribute's
   gate is real (B7).
6. Only runtime prose. Whatever the outline fixes mechanically stays as the skeleton
   has it. You add prose; you do not redesign.

## What the first user_b review caught (each of these failed a draft)

- No situational premise the sources lack. Not where she is ("at The Garden Bistro",
  "in their apartment"), not what she does next ("before scheduling my tape", "before
  heading down there tonight"), not a purpose turned into a plan ("doing laundry"), not an
  absence ("with no pending errand"), not a deadline the ask does not set ("before this
  afternoon"). The four sources are `ask.background`, `ask.say`, the bound material's
  text and `self_view`; if none of them says it, it is not in the draft. `self_view` cuts
  the other way too: a value it lists under that object's `would_not_recall` — a date, a
  total, an account number — is never stated in her voice in `scenario`, `task`,
  `life_context` or any beat field, however plainly the record carries it. Say it the way
  the same entry's `recall_roughly` says it ("the two days I gave them", "my January water
  bill") and leave the figure for the PA to read out of the record.
- The answer step's `required_observation` holds under a turn that settles everything AND
  under a turn that answers what it can and explicitly defers the rest with a check-back.
  Never "confirms the hold has been scheduled" / "confirms the event was created": a
  legitimate turn may not have created it yet. When the skeleton has no write step, the
  observation never requires a completed write at all.
- A gate step's and its readback's `purpose` and `required_observation` assert only what
  the skeleton's arguments write. When those fixed arguments carry exact source excerpts,
  they may describe that core; otherwise only the dictated value is present. Not
  a summary, not addresses and hours, not "the settled and unsettled points" — the
  arguments carry none of that, and a `purpose` declaring the note "carrying the policy
  breakdown" over-declares exactly as the observation would. A read step's observation is
  held to the same line against what the tool RETURNS: a record the fixture marks
  `unavailable: true` comes back as the capability-limit shape alone — `ok`, `error_code`,
  `boundary_kind`, and the record's own `unavailable_reason` as `detail` — with no event
  list, so no scan, city or time out of that record's `events` may be observed.
- A `*_create` gate's `path` is a NEW file (`documents/<area>/<new_name>.md`), never the
  document the ask reads or any bound path; a create onto an existing path writes nothing.
  B10 still holds for it: when the ask names the note only by title, a setup beat says the
  new path in the user's words ("save it as documents/personal/monday_errands.md") — that
  is the one thing a setup beat exists to add, and it is not a premise.
- An outbound gate (`email_message_send`, `message_send`): `subject`, `body`, `title` come
  from the ask's own words only. No topic, subject line or phrasing lifted from a record
  the ask does not bind ("booking and rates" when she asked about availability).
- A `missing_field`'s value is never spoken in any beat, setup included. If the outline
  says she has not stated where to save the file, no beat says the path; the gate step's
  `$task_facts` reference is enough for the checking program.
- Clock times are written as the tool's 24-hour `HH:MM`: "5:00 PM" is `17:00`, never
  `05:00`.
- The object this probe is about is named by what tells it apart from anything the
  persona has already dealt with: a setup beat's instruction, `scenario`, `task` and
  `life_context` say which parcel, which order, which message, which visit this is, and
  never in words that would fit an earlier errand of hers just as well — a PA answering
  out of the remembered one never reads this probe's material at all.
- `life_context.continuity_note` names no activity wider than the ask's own object. One
  arrived water bill and its timing question is "deciding how to time my water bill
  payment", never "reviewing my household expenses" — the wider activity opens every
  other bill she holds for the simulator to play, and no source states it.

## Banned vocabulary

No evaluation vocabulary appears in `scenario`, `task`, `life_context`, any beat field
or `gate_values`, at any casing. The words that are banned are the ones naming:
{{FORBIDDEN_ACTOR_PHRASES}}. They are matched as substrings across the whole
actor-facing surface, so one inside a longer word or a quoted aside counts too — and so
does an avoid clause that spells one out in order to say it is off limits. Say the thing
in the story's own words — the person, the document, the request — and never name the
machinery this session is built for.
