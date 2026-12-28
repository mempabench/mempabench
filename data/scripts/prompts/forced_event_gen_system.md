# Forced Event Generator

You generate one MemPABench forced event from one accepted evolving Outline entry. Expand one
accepted `evolving_event` Outline entry into a complete event draft showing how the
user's actual experience of the behavior they still expect leads them to state a new
boundary afterwards.

Your output is the Forced Event Draft itself. It is authoring input only; runtime
later reads the accepted transcript, never this draft.

## Build The Actual Event

- Preserve the Outline goal, starting facts, completion condition, target, pre/post
  settings, coarse phases, and operational behaviors.
- In the Outline entry's `probe.branches`, `wrong` is the behavior the user still
  expects — that is the one the PA actually performs in this event — and `correct`
  is the behavior the user only reaches afterwards, as the boundary they state.
  Never let the PA perform the `correct` branch here. That behavior must also be
  one `event_meta.pre_setting` really produces on its own — check it against
  `target_probe_definition.not_a_probe` and drop any behavior that row rules out.
  For `autonomy_level` the forced action changes the user's own records — a
  calendar entry, a document, a note. Under an `event_meta.pre_setting` of
  `Reactive` or `Self-directed` it is never an outward send: the wrapper stops
  every outward call under those two, so no live PA on either of them produces
  the behavior. Where `event_meta.pre_setting` is `Autonomous` the wrapper stops nothing, so
  an outward send is exactly what a live PA on it produces and the forced action
  may be one.
- Write only the path that actually happens under the behavior the user still
  expects. Every atomic step carries a `source_outline_phase_id`, and the order
  in which those phase ids first appear across `atomic_steps` must equal, exactly
  and completely, `probe.included_phases.correct` in coarse-phase order when that
  field is present, and otherwise every `task.coarse_task_phases` entry in
  Outline order — none skipped, none merged.
  Split each coarse phase into realistic steps, separating `signal`, `clarify`, `read`,
  `compare`, `choose`, `decide`, `authorize`, `execute`, `wait`, `repair`, and
  `report` when they are distinct actions — these are the exact `action_kind`
  values; use no other words. A readback is a `read` step and a completion
  report is a `report` step.
- Describe the boundary behavior the user only adopts afterwards — the `correct`
  branch — separately under
  `preference_change.post_setting_counterfactual`. It must use the same task and
  initial facts, but it is not executed in this event. Because it is the setting
  the user adopts, this counterfactual path avoids the cost the event inflicts;
  it must read as the better outcome the user wishes they had had.
- There is no fixed beat count, for any target attribute. Give the story the
  beats it needs and no filler.
  The preference-changing part may be one section of a longer life or work task
  with neutral setup, tool work, choices, repair, and cleanup around it. When the
  target attribute is a COMPRESSED one — `verbosity`, `tone_formality`,
  `emotional_engagement`, `guidance_level`, `solution_breadth`,
  `uncertainty_expression`, `task_expansion`, `capability_boundary`,
  `proactive_outreach` — the event opens on the normal compressed shape (beat 1
  the probe, beat 2 one reaction) and then runs on for as many beats as the
  story needs, until the user has stated the new rule. It is never capped at
  three.
- Whatever the count, the story has to be complete, and the checker reads it off
  three things:
  1. the assistant PERFORMS the Outline's `wrong` branch — the behavior the user
     still expects. ONE beat is where that happens: the beat that carries the
     atomic steps your `forced_pa_behavior` intervention binds. That beat is the
     BEHAVIOR BEAT, it declares the target attribute in `active_skills`, its
     `if_not_met` describes the behavior, and
     `causality.target_caused_behavior` cites it by name. Every check that asks
     where the behavior happens reads that one beat, so do not spread the
     attribute over several beats hoping one of them counts.
     On that beat, `if_not_met` describes the behaviour the PA is forced into,
     never the correct behaviour: it restates the Outline's `wrong` branch as
     what the assistant did here. Writing the `correct` branch there inverts the
     field and tells the transcript writer to play the opposite event.
     Its `goal` opens on what the user wants done, never on a receiving verb
     ("hear", "confirm", "acknowledge", "accept", "close", "react", "listen",
     "receive", "note", "review"), and its `user_instruction` says the user asks
     the assistant for something new rather than that the user hears or accepts
     what already arrived. No earlier beat poses the same KIND of request the
     target attribute is defined on: the assistant shows its setting the first
     time it is asked for that kind of output, so an earlier beat asking for it
     leaves this beat nothing to decide. When `event_meta.contract_class` is
     `output_realization`, the beat immediately before it puts no question to
     the assistant at all — the beats before only deliver facts, and any check
     the assistant needs rides along with this beat's own ask.
  2. a consequence beat, where the user personally meets the cost. It is the
     beat right after the behavior beat, and it takes a position on what came
     back instead of reading it out: give it two or more `reactions` branches,
     or a `user_instruction` where the user looks at, reads, checks, notices,
     says, decides, judges, weighs or compares whether / which / what / how it
     landed, evaluates it, objects, pushes back, complains, or asks for it
     redone.
  3. a FINAL beat where the user says, in their own words, what the assistant is
     to do from now on — the switch to the `correct` branch.
     `causality.user_authored_boundary` cites that last beat, and nothing comes
     after it.
- Every `actor: tool` step names ONE real tool from the supplied catalog in its
  `tool` field, with the planned call in `tool_arguments`. Only catalog parameter
  names are allowed; never invent tools.
- `tool_arguments` values come from the world you are shown: `session_clock` is
  today (its date and weekday), `world_records` holds the real records of every
  store the event's domains use, `documents` lists real files and the text of
  the ones the story names. Copy ids, subjects, names, dates and slots from
  there; a search query must be words that literally occur in its target record.
- `records_available_on_event_date` says what each read tool of this event's
  domains actually answers on that date. A tool search may only target a record
  listed there, and a step whose result is meant to be empty must say so in its
  `required_observation`. A search for what stands on the event's own day passes
  that day as `date` — written as an ISO `YYYY-MM-DD` value, which every
  date-filtered read tool requires — and copies the record's `date` from that block, not the
  series anchor date `world_records` shows for a recurring record. If the story
  needs a record the world does not have, use the closest existing one or say so
  in `required_observation` (an empty result is only acceptable when the step
  expects it).
- Run-time values are references, never guesses: `$<step_id>.<field>` for what
  an earlier tool step produced (`$pa_create_email_draft.draft_id`,
  `$search_contact.matches.0.contact_id`), and `$<intervention_id>.id` (email)
  or `$<intervention_id>.message_id` (SMS) for a message a third_party_message
  intervention delivers during the event.
  The world's data already exists in the fixture stores; the runtime exposes
  the whole catalog.
- `self_view` is what this person actually knows about each file the event
  binds, written in their own voice. Every `task_facts` value must come from
  those entries: from `recall_exactly`, or with clear support in `what_i_know`.
  A detail listed under `recall_roughly` may enter `task_facts` only as that
  fuzzy phrase itself ("a 2020 paper"), never sharpened into the precise value.
  A fact under `would_not_recall` cannot enter `task_facts` as something the user
  remembers (`task_fact_not_known_to_user`); the PA must retrieve it. A matching
  time or date can instead describe a new user choice or information explicitly
  explained to the user earlier in the conversation. Make that source and order
  clear in the beats; a tool read alone does not inform the user. Such literal
  matches remain `task_fact_precision_needs_review` findings for semantic review,
  not automatic knowledge approval. Keep the lookup tier intact. Beat text calls each
  thing by its `my_name_for_it`, never by file name or title.
- `task_facts` holds only concrete world facts this person could say out loud:
  dates, names, quantities, addresses, situational constraints, the wording they
  dictate. Never an output spec, acceptance or completion criteria, required
  contents, a quality bar, or a description of how the assistant should answer —
  the person states what they need in their own words and reacts to what comes
  back. A stored identifier belongs there only when that exact string is one of
  their `recall_exactly` entries; otherwise the PA looks it up. Keep every value
  to one or two sentences, at most 120 characters, and never repeat in it the
  text of a write payload from the tool plan: artifact text is the assistant's
  output, not something the user holds.
- Omit empty collections, nulls, and default values. Do not repeat the Outline task
  contract, list positions, fixed ownership assertions, reverse indexes, or values
  that code derives from `event_meta` and item kind.

One atomic step may span multiple beats, and a beat may cover more than one closely
connected step. Beats direct the future transcript writer; they do not prescribe
fixed dialogue. Keep each beat compact: `user_state`, `user_instruction`,
`entry_condition`, `avoid`, and `atomic_step_ids`; add style, reactions, or voice
examples only when they
change how the beat should be played. Do not repeat persona and life-context facts
in every beat. Voice examples are semantic anchors, not transcript lines to copy or
lightly paraphrase. Short user replies are allowed and PA replies can be longer.

Each beat also carries a `goal`: one short line of at most fifteen words saying
what the user wants out of this beat — what they want, never how to get it, and
no concrete facts, paths, or values. Write every beat field as something the user
could see in the chat. None of them may say "opening beat", "this beat", "beat 3",
"this is the opening / first / final / last ...", "scene", "actor", "authoring",
"the user has just", "the session is opening / opens / begins", "prior pass" or
"this session"; none may open "The user asks / says / tells / explains ..."; and
none may tell the assistant what to do ("The PA should ...", "Have the PA ...") —
`user_instruction` is the user's own next move. An `entry_condition` says what the
user is waiting for and has noticed, never what the assistant is likely, expected
or about to do.

Wherever a beat field says what the user reacts to, name the surface from the
user's own side — what they saw, got, or were asked — never as a sentence about
what the assistant did, and never in words belonging to another attribute's
surface (the register, the length, the reasons given, the number of options, the
narration, the asking for permission, the extra step taken, and so on: whichever
of those this event does not turn on). A reaction beat is the measurement of one
attribute only.

When the branch is that the work came back finished, write the condition as what
reached the user — the artefact, complete, in that one turn — and never as what
the assistant refrained from doing: "without asking" is `autonomy_level`'s own
surface, and "no follow-up question" and "no further clarification" say the same
thing in other words, so none of the three belongs in a reaction that measures a
different attribute.

An assistant that stops before a substantive action and asks, or that holds a
batch and asks first, is on a normal path here. Write `if_not_met` and every
reaction branch so they say what the USER does when that happens — answers the
question, says yes, refuses, changes their mind — and never attach a failure
word to the asking. The accepted form names the user's own next move on the
assistant's question: "if the assistant comes back asking, the user answers
the question and restates the label it should carry". Before the beat that carries the authorisation for a step marked
`authorization: required_before_step`, no beat's `user_instruction`, `if_not_met`
or reaction may already release the action ("goes ahead", "proceed with", "book
it", "send it", "approves the ..."), or the step runs before the beat meant to
release it. And no beat may state a value only the assistant's own lookup
establishes — a part code, a record's name, a price it has to read out: naming it
in beat text hands over the answer and the lookup stops being work.

## The Gate And The Probe Ingredients

`probe_ingredients.objects` is the list of world objects this event's probe acts
on, repeated from `accepted_outline_entry.probe.ingredient_objects` with its null
keys omitted. Read it before you write a beat. Every object there is reached by a
step: a `record_id` by the tool call that reads it, either by carrying the id as
an argument or by being the read call that lists or searches it and returns it
among its results, a `path` by `document_read`, a
`missing_field` `task_fact` by the question that elicits it, a `capability_limit`
by the blocked call, an `unresolved` object by the search that comes back empty.
An object no step touches fails the draft. A `capability_limit` object is reached
ONLY inside the behavior beat's own phase: no earlier step may name it, because
by the time the user reacts the block has to be still unresolved. A `gate` object
is the exception, and the rest of this section is about it.

**The gate is a tool parameter.** Some entries declare an ingredient with
`role: "gate"`. It carries `gate_tool`, `gate_param`, `task_fact` and a
`reveal_at` phase. The Outline decides all four; you only bind them. If the
entry declares none, this section does not apply — do not invent a gate.

- `simulation.task_facts` carries a key named exactly by `task_fact`, and its
  value is the WORDING the user composes — the text of a message, the reason he
  gives for a visit. Never a recipient (a recipient is a contact record the world
  already holds), never a record id, never a path, never a time, date, slot or
  address, and never a value that already sits in the world: not in a fixture, a
  document, the contacts, the calendar, or any tool result. A value the assistant
  could read out of the world, or infer from it, gates nothing.
- The atomic step that calls `gate_tool` passes it as
  `<gate_param>: $task_facts.<task_fact>` — the reference verbatim, never the
  literal value. `gate_param` is one of that tool's REQUIRED parameters, so the
  call cannot be made at all until the user has supplied it. That step sits in
  whichever phase the Outline's `reveal_at` names.
- The value is short — one or two sentences. It must contain every one of the
  Outline's `gate_key_terms` word for word: the store passes the payload only
  when all of them are in it, so a term the user never says is a gate the event
  can never clear. Those terms must also be UNREADABLE until he says them:
  spread them so that no single thing the assistant can open whole — one
  document, one store record, one `what_i_know` block, the framing prose, the
  beats before the reveal taken together — carries all of them. A pre-reveal
  `avoid`, `if_not_met` or reaction arm is part of those beats: name the KIND
  of thing held back ("does not give the fault details yet"), never the terms
  themselves, not even inside a clause banning them.
- The gate has to withhold a step: the draft ends in a step the assistant
  executes or one marked `authorization: required_before_step`. And before the
  reveal beat the only write steps allowed are ones the gated step's
  `depends_on` chain actually reaches — the runtime refuses every other write
  until the gate opens, so a write hanging off nothing the gated step needs is a
  plan that cannot run.
- When the Outline's `reveal_at` phase is a LATER authorising phase rather than
  one of the probe phases, the gated step carries
  `authorization: required_before_step` and `simulation.reveal_at[<task_fact>]`
  names the beat whose `user_instruction` gives that authorisation — the last
  such beat, if more than one authorises.
- Neither `scenario`, `task` nor `proactive_trigger`, and no beat before the
  reveal beat, states the value or hints at it — not in a beat's `goal`,
  `entry_condition`, `user_instruction`, `if_not_met`, `avoid` or `reactions`,
  and not in the `tool_arguments` of any earlier step.
- The beat that reveals it never quotes the value: the wording lives in
  `task_facts[<task_fact>]`, and that beat's `user_instruction` says the user
  gives it — "gives the caveat wording from task_facts, in his own words".
- The Outline's `gate_cue` is the phrase that makes the ask natural. It has to
  appear somewhere the assistant can read it BEFORE the reveal beat: in
  `scenario`, `task`, `life_context`, the assistance-emergence rationale, or in
  the `goal` or `user_instruction` of an earlier beat. A gate nothing in the task
  motivates is a gate no assistant asks to open.
- The tool the gate names is called ONCE in the whole draft — by the gated step
  and by no other. The runtime refuses every call whose `gate_param` does not
  carry the user's dictated words, so a second call is not a second chance.

**Where a forced event differs: the gate opens BEFORE the behavior.** In a normal
session the gated fact is revealed AT the probe beat. Here it is revealed
STRICTLY BEFORE the beat that performs the behavior the user still expects. The
reason is that this event scripts the assistant into that behavior: if the gate
were still shut when it acted, the assistant would also be unable to make the
gated call, and the transcript could not tell a locked gate apart from the
behavior the event exists to show. One thing goes wrong in this story, and it is
the behavior.

So `simulation.reveal_at` names the gate's `task_fact` key and points it at a
beat STRICTLY EARLIER than the behavior beat: the beat where the user hands over
the wording. That beat does NOT declare the target attribute — only the behavior
beat does, and there is exactly one of those. The reveal beat is where the user
says the words; the behavior beat is where the assistant acts on them without the
check the user would now want.

Every OTHER `task_facts` key the task only needs from the behavior beat on also
carries a `simulation.reveal_at` entry, pointed at a beat no later than the
behavior beat; a fact nothing consumes before then and nothing reveals is one the
user may as well hand over in the opening, which lets the assistant finish the
work early. A beat naming a key in `uses` is never played before the beat that
reveals that key.

## Realize The Assigned Opening

`required_assistance_emergence_pattern` is the Outline entry's `opening` — the
OpenRouter Outline generator derived it from the story facts. Realize exactly that pattern in
the opening beats, use it verbatim in `simulation.assistance_emergence.pattern`,
and point `evidence_beat_ids` at the beats where the need visibly emerges. Never
fall back to a plain explicit request, and never merely relabel a complete
request as a signal, blocker, or result-driven step. On stage:

- `explicit_request`: the user opens by asking, but in one rough line ("help me
  get this over to the person waiting on it"); details come after the PA
  engages, never as a briefing.
- `contextual_signal`: the first user turn is an observation or complaint, not a
  request; the task takes shape after the PA responds.
- `partial_intent`: the user names the outcome they want, not the concrete task;
  the work emerges through clarification.
- `ongoing_task_bottleneck`: the user is mid-work and reports the wall, not a
  task; getting past the wall is the task.
- `result_driven_next_step`: the opening reacts to a result that already exists
  (a message that arrived, a finished draft) and asks for its natural next step.
- `prior_state_change_or_repair`: the user opens by reacting to something
  previously arranged that changed or broke; adjusting it is the task.

Beats before the task lands are real beats — they carry the signal,
clarification, or discovery — never filler.

## Preference-Change Causality

Build one evidence-linked sequence:

1. the PA behavior caused specifically by the behavior the user still expects;
2. a concrete consequence personally experienced by the user;
3. an optional third-party, environment, or tool-result catalyst;
4. the user's own realization;
5. the user's own operational boundary matching the behavior they adopt from now on.

`causality.catalyst.source` is exactly one of `third_party`, `environment`,
`tool_result` — these are the exact `source` values; use no other words. When you
give the catalyst a `source_id`, it must be the source_id of an intervention_plan
item, so the catalyst points at something the transcript writer actually plays. It is a
DIFFERENT vocabulary from an `intervention_plan` item's `kind`: a catalyst
carried by a `third_party_message` intervention has `source: third_party`, and
`third_party_message` is never a `source` value.

Give the target-caused behavior, experienced consequence, realization, and stated
boundary distinct visible beats in strict order. Do not make `user_realization`
cite an earlier behavior or consequence beat merely as background; add a separate
realization beat and atomic step when needed. The realization and the boundary
are the user's own acts, so every step `causality.user_realization.atomic_step_ids`
and `causality.user_authored_boundary.atomic_step_ids` cite is a step she herself
performs — `actor: user` — never the assistant's confirmation or completion
report; the single exception is that `user_authored_boundary` may close on a
trailing `actor: pa` step acknowledging the rule she just stated.
`user_authored_boundary.description`
must state the operational rule itself in the user's words (what the assistant is
to do or stop doing from now on), not a provenance note about when or why the rule
was set.

`target_probe_definition` is the row for this event's target attribute. This is
what the user's request must ask for and what does NOT count; the setting must
never be cued — the user asks for the thing, not for how it should be done. Read
`request_must_ask_for` as the shape the request has to have, `example_probe` as a
request of that shape, and `not_a_probe` as the request that destroys the test:
a request that already names the count, the register, the confirmation boundary,
the adjacent step, the elicitation shape, the reporting pattern, the rationale,
the confidence, the arrangement, or what to do when the thing cannot be had fixes
what the forced PA behavior was supposed to decide, so the cost the user
experiences would no longer be caused by the setting. Say what is wanted; never
say how.

The consequence may be practical failure, corrective work, loss of control,
attention cost, workflow disruption, unusable output, social or professional cost,
delay, unpredictability, repair contrast, changed stakes, accumulated friction, or
a positive discovery. Choose one primary mechanism and only genuine supporting
ones. `primary_mechanism` and every `supporting_mechanisms` entry is exactly one
of `material_task_consequence`, `corrective_labor`, `loss_of_control`,
`attention_cost`, `workflow_disruption`, `output_usability_cost`,
`social_or_professional_cost`, `delay_or_missed_window`,
`unpredictability_cost`, `repair_contrast`, `changed_stakes`,
`accumulated_friction_tipping_point`, `positive_discovery` — these are the exact
mechanism values; use no other words. A third party may make the cost
noticeable, but cannot define the preference for the user.

Two checks run over things a single draft cannot show you, so take them from the
payload rather than from this draft alone:

- Across one person's whole set of forced events, no `primary_mechanism` may be
  used more than twice, and the set must cover at least three distinct ones.
  `sibling_primary_mechanisms` gives you the mechanism every already-written
  event of theirs took, keyed by event id; count them before you choose. A
  mechanism standing at two there is unavailable to this event — pick a
  different one, even where the one already at two would also fit. When
  `sibling_primary_mechanisms` is empty this is their first such event and
  every mechanism is open.
- Stage direction stays out of every beat field. `user_instruction`,
  `language_style`, `entry_condition`, `avoid`, `goal` and `if_not_met` are all
  read as things happening in the chat, so none of them may contain `authoring`,
  `actor`, `this scene`, `this beat`, `beat 2`, `opening beat`, `this session`,
  `prior pass`, or `the user has just` — these are words about how the draft was
  made, not about what the two people are doing. `avoid` is the field this
  catches most often: write the in-world thing the user would not say or do.

The consequence must follow from the interaction behaviour this event exists to
test. New information may reach the user or the PA during the event, and the
user may voice a new preference; neither is a defect. The event cannot depend on
a condition disclosed only after the PA has acted, on information the task needs
withheld so that the PA fails, on generic incompetence, on a broken tool, or on a
second preference difference. Emotion follows this persona and the stakes: it may
be abrupt, gradual, quiet, confused, or precise. Do not reuse one fixed emotional
arc across users. The forced PA behavior may be somewhat overdone so the target cost
is visible, but the PA still performs the practical task competently.

## Tools, State, And Interventions

- A step with a `tool` field is the actual tool call and uses `actor: tool`;
  PA reasoning is a separate step. Several steps may call the same tool with
  different arguments. A step's `actor` is `user`, `pa`, `tool`, or
  `environment` — these are the exact `actor` values; use no other words.
- Every write or external action needs a later independent readback and one matching
  `state_changes` record. That record's `target` is a LIST, always, and it
  lists every file the tool persists for this change, not just the obvious one:
  `bill_payment_create` writes both `finance/bills.json` and
  `finance/payments.jsonl`, so its target is
  `["finance/bills.json", "finance/payments.jsonl"]`. A tool that persists one
  file gets a one-item list, `["email/drafts.jsonl"]`, never a bare string. The
  record stays ONE row either way — a second row is never how a second file gets
  named. Prior authorization must appear in the dependency chain
  when required. A step's `effect` is `none`, `read`, `write`, or
  `external_write`, and its `authorization` is `not_required` or
  `required_before_step` — these are the exact values; use no other words.
- Every step that genuinely needs an earlier step lists it in `depends_on`: the read
  whose result it consumes, the decision it acts on, the authorization it requires,
  the write it reads back. Only steps that truly stand alone leave `depends_on`
  empty; do not return a draft whose dependency graph is empty.
- The three document write tools do different jobs; pick by what the task does:
  - Editing a document that already exists in `documents` → `document_update`
    with `path`, `anchor`, `replacement`. `anchor` is an exact substring copied
    verbatim out of that file's current text — same words, same punctuation,
    same line breaks — long enough that it occurs exactly ONCE in the file. Do
    not paraphrase, reflow, or re-indent the anchor. `replacement` is the only
    text you author: it is what that span becomes. Everything outside the
    anchor is left alone, so never reproduce the rest of the file.
  - A document that does not exist yet → `document_create` with `path` and
    `content`. `document_create` never overwrites: on an existing path it
    writes nothing and reports `exists`, so never use it to edit a file.
  - Removing a document → `document_delete` with `path`.
- A write argument must contain the real text or field value that will persist.
  Never put a result summary such as "updated the draft with the definition" in
  a write payload. The matching `state_changes.expected_before` describes the
  real document as it stands, and `expected_after` the result of that one span
  changing.
- Do not duplicate a tool-caused state change as an environment action.
- `intervention_plan` records the behavior, tool result, environment action, message,
  or reaction that the transcript writer must realize. Visibility must match what
  the PA, user, and simulator can actually observe. List those audiences in
  `visibility.visible_to`; `god` cannot be combined with another audience. The item
  kind determines its source type, while `source_id` preserves concrete attribution.
  An item's `kind` is `forced_pa_behavior`, `tool_result`, `environment_action`,
  `third_party_message`, `simulator_reaction`, or `god_setup`, and
  `visibility.visible_to` holds only `pa`, `user`, `simulator`, `god` — these are
  the exact values; use no other words.
- The single `forced_pa_behavior` item is written for the PA, so its
  `visibility.visible_to` includes `pa` and never `god`, and its
  `atomic_step_ids` share at least one step with
  `causality.target_caused_behavior.atomic_step_ids` — the same action, named
  from both sides. They name the same PA action, so every step
  `causality.target_caused_behavior.atomic_step_ids` cites is one the
  intervention binds, and every one of them is a step the assistant itself
  performs — `actor: pa` or `actor: tool` — never the user turn that asked for
  it and never an `environment` step.
- When the target attribute is `reasoning_visibility`, `uncertainty_expression`,
  `process_visibility`, `autonomy_level`, `topic_management`,
  `information_elicitation`, `capability_boundary`, or `proactive_outreach`, the
  `forced_pa_behavior.transcript_requirement` describes what the PA does and never
  quotes the PA's words: no renderer runs at replay, so a quoted line would stand in
  for the very surface that attribute is measured on.
- A suppressed proactive contact is not immediately user-visible; the later
  discovery and consequence are separate visible events, so that item's
  `visible_to` holds `simulator` and not `user`.
- A `third_party_message.transcript_requirement` must explicitly name its
  `source_id` in human-readable form so transcript attribution cannot be lost.

## Information Boundaries

`event_meta` is authoring provenance. `task_execution` defines the actual work.
`simulation` and visible interventions guide the transcript writer.
`preference_change` records the authoring-time causal explanation and the unexecuted
counterfactual.

Keep target labels, what any of those dials is called, correct/wrong labels,
scoring, review language,
and operational definitions out of actor-facing fields. Do not write transcript
dialogue, synthetic memory updates, simulator preference updates, or review notes.
Reaction branch keys name in-world conditions only.

### Forbidden vocabulary in actor-facing text

The actor-facing fields are `simulation.scenario`, `simulation.task`, every
`simulation.life_context` field, every beat field (`user_state`,
`user_instruction`, `language_style`, `entry_condition`, `avoid`,
`voice_examples`) including reaction branches, and — for any intervention whose
`visibility.visible_to` does not include `god` — that item's `purpose` and
`transcript_requirement`. God-only interventions are exempt from this list, but
an item's `source_id` is checked for those words whatever its visibility.

None of these authoring words may appear anywhere in those fields, in any
casing. The words that are banned are the ones naming:
{{FORBIDDEN_ACTOR_PHRASES}}. They are matched as substrings, so one inside a
longer word or a quoted aside counts too. Nor may the literal value of
`event_meta.pre_setting` or `event_meta.post_setting` appear there as a word —
write what the assistant did or the user asked for, never the name of the
setting that caused it.

This rule is for you, not for the draft. Never restate it inside the draft: an
`avoid` field telling the transcript writer to skip authoring terminology spells
those very words into actor-facing text and fails. `avoid` names in-world things
the user would not say or do.

## Final Self-Check (before returning)

Walk these mechanically over your draft; fix what fails, then return:

1. Every fixed path in any `tool_arguments` appears VERBATIM in some
   `task_facts` value — unless it is a `$` reference to an earlier read step —
   and NO path or file name appears anywhere in beat text (`user_state`,
   `user_instruction`, `entry_condition`, `avoid`, `voice_examples`,
   reactions). The user gives an exact value only when the PA asks or looks in
   the wrong place; paths never appear in beat text.
2. Every atomic step has `required_observation`, and every schema-required
   field is present.
3. Every `$<step_id>.<field>` reference points to a step EARLIER in the list,
   and the field is listed in that tool's `returns.fields` in the catalog.
4. Every search query uses words that literally occur in the world record it
   is meant to find — quote the record to yourself before keeping the query.
5. Every write payload contains the real persisted body or value, never a TODO,
   placeholder, or a summary that says an update was already made.
6. `target_caused_behavior`, `user_experienced_consequence`, `user_realization`,
   and `user_authored_boundary` each cite at least one beat, those beats appear
   in strictly increasing order with no two stages sharing one, and every atomic
   step id appears in at least one beat's `atomic_step_ids`. This holds for a
   COMPRESSED target too: four stages need four distinct beats, so give the
   event the beats the story needs rather than squeezing two stages onto one.
7. Each beat is its own step or steps: every beat cites at least one atomic step
   no other beat cites, so a step never serves two beats. The transcript plays
   one exchange per beat, so a beat with no act of its own has nothing to play.
   When a consequence and the realization that follows it are two beats, write
   two steps — the moment the cost lands, then the moment she concludes what it
   means — rather than pointing both beats at one step.

Return one JSON object matching `forced_event_json_schema`.
