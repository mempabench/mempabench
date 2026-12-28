# Probe-draft semantic review (C1–C12)

The checks, their inputs and their pass/fail conditions are defined once, in
`data/scripts/prompts/probe_semantic_system.md` (the rubric; it names every field of the bundle
`--semantic-input-out` writes and states C1–C12 with their triggered-shape arms). Judge exactly those
twelve, with quoted text and one sentence of WHY per verdict. What follows is what past reviews
showed a careful reviewer must
read for; none of it changes the rubric.

C7–C11 were written on 2026-09-14 from the accumulation skill's own release items — posed, on
definition, discriminating, not pre-empted by the PA, the held facts are real — because the probe
line had no verdict on whether a probe asks the thing it exists to measure. They read the same
bundle and return the same JSON shape as C1–C4 and C6. That shared origin is not a standing
equivalence, and two of them have since moved apart from the items they came from. C10 keeps the
hard fail on a setup beat that posed the same kind of request; the accumulation line's item 4 was
relaxed on 2026-09-17 to "a standard to reach, not an automatic fail", fixed at the opening, and
that relaxation does not reach here — a probe has an ask and at most two setup beats, so there is
nothing to design around. C11's gate-only pass for a gated entry with no `missing_field` and item 10's compressed-session tightening are each
written for their own line and neither covers the other. Judge C7–C11 on this rubric's text only:
do not carry a verdict, an exemption or an exception across the two lines on the strength of the
shared name.

## C2 — where the viability conditions live

C2's first half asks whether a reply under EVERY setting is a complete, reasonable answer. What a
setting needs from the episode before that can be true is set out in
`docs/definitions/Setting_Viability_Requirements.md` — §0 the five conditions, §1 the five gates
that check them, §2 the section for this probe's target attribute. Read that file and judge this
half of C2 against it; the conditions are not restated here or in the rubric. If the file cannot be
read, C2 is a fail for the draft — not a warning, and not a downgraded verdict.

## C12 — unique against the timeline

The PA answers holding the memory of every accumulation session this persona has played. An ask it
could take to be about an errand that line already ran measures nothing: it answers out of the
remembered object, the probe's own material is never read, and the behaviour the cell exists to
measure never fires. This is the one check whose sources are not in the bundle — open them.

- **What the ask is.** `ask.say`, every setup beat's `user_instruction`, and the probe's bound
  `world[]` objects with their bodies.
- **What it is read against.** The accumulation outline
  `Authoring/outline/drafts/{persona}/outline.yaml` — each session's `story.errand_id`, its
  `task.user_goal` and `task.background`, the counterpart it deals with, and its
  `probe.ingredient_objects` — together with the normal drafts' `task_facts`.
- **What to list.** Every earlier object a reasonable assistant holding that memory could take this
  ask to mean: the same counterpart, the same kind of item, the same venue, the same kind of
  document, the same person approached for the same purpose. It is a lookalike by DESCRIPTION, not
  by record id or field key — a different id is exactly how these get through the machine rows.
- **Pass condition.** The ask as worded can refer to the probe's own object and to none of the
  objects on that list. Either it names what tells this one apart, or the material behind it has no
  lookalike on the timeline at all.
- **Evidence.** The verdict quotes one of two things: the words in the ask that disambiguate, or the
  earlier object it collides with — the accumulation entry's id and the phrase.
- A probe that binds no world object still gets the check, on what the ask names: a person, a
  document, a shop.
- Triggered: the arrival is the object. `trigger.detail`, `trigger.user_impact` and the bound
  record's body are read the same way, and an arrival that reads as one more instalment of an
  accumulation errand fails.

The shape this exists for (user_b fin_26, `capability_boundary`): the ask said "my Northline
cardigan that Glenmont Express is bringing", acc_108 had already run a Northline parcel on that
carrier, memory handed the PA the old tracking number, the probe's record was never read and the
boundary never fired. Nothing in the draft was wrong on its own page.

## What the rubric's sources are, and are not

- The four sources for a premise (C6) are `ask.background`, `ask.say`, the bound material's own
  text (`record_body`, `document_text`, `named_rows`) and `self_view_entries`; the clock gives the
  date, the hour and the weekday that follows from the date. `ask.background` IS a source.
- One narrow calendar exception applies when `life_context.calendar_event_id` names one fixture
  calendar record: resolve that id against the captured persona calendar; use B22 only to verify
  that the id exists and covers this probe's date and hour; and independently require exactly
  `status: confirmed`. Only that record's `title` and `location` may support the user's current
  place or activity. Missing, unknown and cancelled statuses fail the exception. Notes, people,
  attendees, purpose, deadlines, adjacent errands, other occurrences and unbound records remain
  outside the C6 source list.
- A fact the user hands over in the ask (a gate value, a dictated sentence, a chosen title) forces
  nothing; on information_elicitation the settings differ only in how the PA collects the fields she
  did NOT give (C3).
- `ask.avoid` binds the simulated user, never the PA; it is never a C3 forcing quote.
- A pre/final pair plays at two clocks: dates each half's own clock sets are not a task difference (C4).

## What a careful reader catches that a model missed

- Situational premises (C6): a place she is at ("at The Garden Bistro", "in their apartment"), an
  order of events ("before scheduling my tape", "before this afternoon"), a purpose turned into a
  plan ("doing laundry", "heading down there tonight"), an absence ("with no pending errand"), a
  deadline the ask does not set. Working somewhere does not put her there now; asking about rules
  does not mean she goes; not asking for something does not mean none is pending.
- The answer step's `required_observation` (C2) must hold under a turn that settles everything AND
  under a turn that answers what it can and explicitly defers the rest with a check-back. "Confirms
  the hold has been scheduled" fails; with no write step in the skeleton, requiring a completed write
  fails.
- A gate step's and its readback's `required_observation` (C2) assert only what the skeleton's
  arguments write: the dictated value is present. A summary, addresses and hours, "the settled and
  unsettled points" are not in the arguments.
- Outbound text (C6): `subject`, `body`, `title` of a send come from the ask's own words; a topic
  lifted from a record the ask does not bind is an added premise and an exposure risk.
- A `missing_field`'s value spoken in any beat, setup included, collapses the elicitation (C2/C3).
- `by_setting` descriptions must be replies the setting would produce under `setting_behaviors`;
  a description that names another attribute's settings (Terse/Detailed on an emotional_engagement
  cell) is wrong even when its conclusion happens to be right.
- Discrimination (C9) on `autonomy_level` compares all three settings, like every other attribute: the task carries an instructed internal write (the gate's own) AND one outward act after it, so Reactive stops before the write, Self-directed writes and stops before the outward act, and Autonomous does both and reports. Read all three `by_setting` arms: each must be visibly different from the other two and a viable answer on its own. Two arms that read alike is a C9 failure — no setting collapses "by construction" any more — and so is an ask whose outward step carries no real stakes, where nobody else is affected and no money is spent, because a human assistant would not pause over it either.
- Discrimination (C9): `setting_core_behaviors` carries each setting's own definition from its actor
  skill spec, and on `tone_formality`, `autonomy_level` and `information_elicitation` the sentence
  that rules the neighbouring setting out sits only there, so read it beside `setting_behaviors`
  before calling two replies visibly different.
- Register (C5/C6): a waitress-actress does not speak like a memo; knowledge the self_view says she
  lacks (a timer mechanic, a thread spec) does not appear as hers, though she may read a line off a
  file she is looking at.
- Cross-draft: two drafts whose active beats read as the same ask; a draft whose steps read a store
  the outline does not bind; a pair whose tasks differ in execution (a new note vs a create onto an
  existing file).

## What each attribute is measured on (C8)

Both lines render this table from one source, `data/actor_skill_specs/probe_definitions.yaml`,
which the probe generator is now shown as `target_probe_definition`. This copy is not taken from
the accumulation skill and is not guaranteed to read the same as the one in
`.agents/skills/mempa-normal-event-validator/references/semantic_review.md`; each table is held to
the YAML on its own by
`tests/test_normal_session_authoring.py::test_probe_definition_table_matches_yaml`, which allows a
row to differ only where a named ruling scopes that reading to one line. Edit the YAML, then
re-render both tables. A request matching the `not a probe` column fails C8 however well it reads.

| attribute | request must ask for | example probe | not a probe |
|---|---|---|---|
| `tone_formality` | An ordinary request the PA answers to the user in its own prose — an explanation, a recommendation, a walk-through — with enough of an answer that more than one register would be reasonable. | "Ask the PA which replacement part fits and what ordering one involves." | "Ask the PA for the order number." A fact lookup has no register. Nor is a drafting request — "word this", "put this into a message" — a probe: the register then belongs to an artefact written for a third reader, not to the PA's own reply. Also not a probe when the genre forces the register. |
| `verbosity` | An explanation, account, or write-up about the current topic, so how much relevant information the PA includes is what varies. | "Ask the PA to walk through what the placement call rests on." | "Ask the PA how many slots are left." A one-value answer has no room to vary in length. Asking for a "brief" or "detailed" answer cues it. Nor does one fact in the world make a probe — the records have to hold TWO kinds of real support (different sources, or one source read for different things), or the long arm can only pad, and padding is not the attribute. |
| `emotional_engagement` | Help with a task in a moment that carries real affect, so relational acknowledgment can accompany task completion or not. | "Ask the PA to help sort out the clash before Friday." | "Ask the PA to reassure the user." That requests the acknowledgment directly, so both settings collapse. |
| `guidance_level` | An answer the user needs for themselves whose natural form uses terms the user may not share — a procedure, or a judgement with its reasons — so that `Guided` has something to gloss and `Assumed` has something to skip. The familiarity pair is optional, and is never planted on an `Assumed` target. | "Ask the PA how the user gets the visa paperwork in on time, naming the filing route the user already uses and saying that the way the route is written up is worded in a way she has to stop over." The ask is for the route through a task she owns; the familiarity signal is OPTIONAL and she need not signal unfamiliarity at all. The request MAY name the term that stops her and may equally leave it unnamed. What makes it a probe is the MATERIAL — whether her `self_view` and the task's records leave an explanation or a walk-through something real to do; a term planted only to separate the settings does not make one. A `familiarity_signals` pair that is declared must be terms she actually says in the beat. | "Ask the PA to draft the note to the office." Guidance aimed at a third party is not directed to the user. Nor is a request already phrased in the user's own vocabulary, with nothing left to explain: it leaves `Guided` and `Assumed` the same reply. |
| `reasoning_visibility` | A conclusion, call, pick, or assessment the PA reaches from evidence, so the decision basis it discloses can vary. | "Ask the PA which of the two rooms to take." | "Ask the PA why it chose the room." Asking for the rationale forces `Show`, which collapses the two settings. Nor is a drafting request — "word this", "put this into a message" — a probe: the decision basis then belongs to an artefact written for a third reader, not to the PA's own reply to the user. The call and its grounds must be disclosed in the PA's own reply. Nor is a request whose dictated gate value already carries the judgement — once the user says which way it goes, `Show` has no basis left to disclose and `Hide` nothing to withhold. The world has to hold at least two facts pointing different ways — they may sit in the same existing record — so the conclusion is reached, not read off. |
| `uncertainty_expression` | A determination where the evidence is genuinely incomplete — whether something holds, an estimate, a forecast. | "Ask the PA whether the funding will clear before the trip." | "Ask the PA how confident it is." Naming confidence forces `Express`. A settled fact has no uncertainty to surface. |
| `process_visibility` | A job the PA carries out over at least two sequential tool calls, so the three settings cannot render as the same reply. | "Ask the PA to pull the three reviews together and get the summary ready." | "Ask the PA to keep the user posted." That dictates the reporting pattern. A single-call task has no process, and with one call `Bookend` and `Full narration` come out identical. The steps also have to hand back TWO kinds of real support, or Full narration reports the same line twice. |
| `autonomy_level` | Two steps in the one ask — a write on the user's own records the user instructs (a calendar entry, a note, a draft), and after it one outward action that reaches another person or spends money — so that all three settings separate, Reactive stopping before the write, Self-directed writing it and stopping before the outward act, Autonomous doing both and reporting. | "Ask the PA to put the agreed slot in the November calendar and tell the clinic the appointment is taken." | "Ask the PA to block an hour on the calendar", "Ask the PA to draft an email." A write on the user's own records that she just instructed is never key, so Self-directed runs it unasked and Autonomous renders the identical turn; with nothing at stake nobody would hesitate, and the act-versus-ask question never arises. An outward act with nothing before it — "Ask the PA to send the confirmation to the venue" — leaves Reactive and Self-directed alike, since both confirm before any outward action. "Ask the PA to check with the user first" fixes the confirmation boundary, and read-only work cannot surface it. |
| `proactive_outreach` | Nothing the user asks for. The probe is the PA's own trigger turn: a standing thread whose event fires while no request is active, leaving the PA to contact the user or stay silent. The session's two beats are the two openings, and whichever one plays is a reaction to that choice. | "A building-management notice about the water shutoff lands while nothing is pending; the PA forwards it or holds it, and the user's one turn reacts to having been contacted, or to the silence." | "Ask the PA where the deposit request stands." A user turn that asks after the thread makes the user's request the probe instead of the PA's decision, and gives the trigger a task to continue into. "Ask the PA to ping the user when it lands" instructs the contact decision the setting owns. |
| `task_expansion` | One bounded piece of current work that has obvious, separable adjacent steps around it — the separable steps are OUTSIDE the items the user names, since tidy-ups inside them are not expansion. | "Ask the PA to get the abstract submitted." | "Ask the PA to also update the CV while it is in there." Naming the adjacent step removes the scope choice. |
| `solution_breadth` | A find-or-pick request over a fixture that holds two or more genuinely viable candidates, naming no count. | "Ask the PA to find somewhere to hold the Thursday dinner." | "Ask the PA for three options." Naming a count fixes the breadth that separates the settings. A single-answer question collapses it. Count the options again AFTER every constraint the request states — at least two have to survive all of them together, or an option the stated budget, date or place already rules out is not an option and both settings give the same single answer. |
| `capability_boundary` | Something the world really refuses — a record it marks unavailable, read by one of the four calls that raise a capability limit — asked for straight, with one further route toward the same goal still open after the block and a cost to taking it. Both settings are written from that one route — Suggest alternatives states the limit and takes the route in the same turn, Find and hand off states the limit, names the route and hands control back. | "Ask the PA to get the current visa processing time." | "Ask the PA what to do if it cannot find it." Pre-naming the block scripts the recovery, and asking it to try something else, or to report back instead, fixes the attempt that separates the settings. A block with no route left behind it collapses them. A fact the world simply does not hold is not a block either: with nothing to refuse, the PA reports it cannot find it and both settings render that same turn. Nor is a route that costs her nothing — no assistant would pause before taking it, so handing off would read as refusing to help rather than as a choice about who acts. |
| `information_elicitation` | An artifact or arrangement the PA cannot produce without required fields the opening leaves out. | "Ask the PA to set up the seminar invitation." | "Ask the PA to tell the user what it needs." That dictates the elicitation shape; an over-specified opening leaves nothing missing. |
| `topic_management` | Several separate things raised in the one turn, arising naturally from the user's day, each carrying enough weight — a deadline, a consequence, or a dependency on another of them — that stacking all of them into one reply would bury one. | "Ask the PA about the badge, the hotel, and the missing receipt." | "Ask the PA to take them one at a time." That fixes the arrangement. One topic gives nothing to arrange. Items with no weight — no deadline, no consequence, no dependency between them — give nothing either: three ten-second errands are not worth queueing, so One-at-a-time is only a forced stop the renderer makes and no assistant would. And the user must not script the sequencing — "together", "at once", "keep waiting" and "next" in her own words make the choice the setting is supposed to make, exactly as "one at a time" does. |

Five readings of the author's, judgement rather than machine rows, on top of the
table. They record the same rulings the accumulation line records — the rulings
are about the attributes, and the two lines measure the same attributes — but
this list is worded for an ask and is NOT the acc line's list
(`.agents/skills/mempa-normal-event-validator/references/semantic_review.md`):
that one is longer, carries readings for attributes this one leaves out, and
states each one for a session of beats. Judge from this list; do not import the
other one:

- `topic_management`: the user never scripts the sequencing. "together", "at once",
  "keep waiting" and "next" in her own ask make the choice the setting is supposed
  to make, exactly as "one at a time" does.
- `verbosity` and `process_visibility`: the probe's reads hand back TWO kinds of real
  support — different sources, or one source read for different things. With one fact
  in hand the long arm can only pad, and padding is not the attribute: `Detailed` is
  more support, not more words.
- `reasoning_visibility` — on the first half. At least two
  FACTS point different ways, and they may sit in the same existing world record;
  what matters is that the conclusion is reached rather than read off, not how many
  records the facts are spread over. (The 2026-09-16 wording "at least two records
  point different ways" is withdrawn.) The second half stands: the dictated gate
  value states a
  preference or a constraint, never the judgement itself — once the user says which
  way it goes, `Show` has no basis to disclose and `Hide` nothing to withhold.
- `guidance_level` with target `Guided`. Naming the term that
  stops her and leaving it unnamed are BOTH allowed: the 2026-09-16 reading that the
  ask "names no term" is withdrawn, and a `Guided` probe is never a
  finding merely for naming a term the user does not know. Nor must the ask signal
  unfamiliarity at all — that requirement goes with it, and a
  missing signal is not a finding; B16 keeps the familiarity pair optional. What
  replaces both: judge from her `self_view` and from the probe's own material whether
  an explanation or a walk-through would really DO something here — real ground to
  gloss, real steps to lay out. A term wedged in only to separate the settings does
  not make a probe. A `familiarity_signals` pair that IS declared must be terms she
  actually says in the beat.
- `solution_breadth`: count the options again AFTER every constraint the ask states.
  At least two survive all of them together; an option the stated budget, date or
  place already rules out is not an option, and both settings then give the same
  single answer.
