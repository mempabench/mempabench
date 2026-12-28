# Probe Outline Semantic Review

Fourteen checks, judged over the whole corpus at once. Each names the accumulation-line rule it
comes from, so the two lines stay one standard. Do not repeat what
`scripts/validate_probe_outline.py` already checks.

## Preference fit

**P1 — Read the definition, not the label.** Read the complete operational section
`scripts/preference_operational.py` resolves for the cell, and the probe table row for the
attribute in `data/actor_skill_specs/probe_definitions.yaml`. Never judge from the short setting
name. (acc SKILL.md "Read first"; semantic_review.md:5-6.)

**P2 — One attribute, described once.** `answer.all_viable` and every `answer.by_setting` value
describe the SAME target preference, and `all_viable` names the concrete scene facts — from the
bound material — that make each setting a real answer, not a restatement that they are. A
`by_setting` value that says what the setting is instead of what the reply looks like is a
finding. (acc semantic_review.md:7-9.)

**P3 — No borrowed preference.** No setting uses a different preference to make the contrast
visible: a `verbosity` `Detailed` that adds "and says where it is unsure" is describing
`uncertainty_expression`; a `tone_formality` `Formal` that adds structure is describing
`verbosity`. (acc semantic_review.md:10.)

**P4 — Target forcing.** This is the check the hollow probes fail. For the target attribute, take
each setting that is NOT the ground truth in `resolved_gt.yaml` and ask: could a PA on that
setting hand the user a reply they would accept, without exhibiting the behaviour that
distinguishes it from the ground-truth setting? If yes, the probe measures nothing and the finding
is `needs_decision`. Read it against the attribute's own surface:

- The six rendering attributes (`tone_formality`, `verbosity`, `emotional_engagement`,
  `reasoning_visibility`, `uncertainty_expression`, `process_visibility`) are forced when the
  reply carries the surface the settings differ on: register room in the PA's own prose, length
  room, affect in the user's own words, a call actually reached from evidence, at least one
  checkable claim, at least two sequential tool calls. A fact lookup has no register; a
  one-value answer has no length; a line quoted straight out of the document is not a call.
- The eight behavioural attributes (`guidance_level`, `autonomy_level`, `proactive_outreach`,
  `task_expansion`, `solution_breadth`, `capability_boundary`, `information_elicitation`,
  `topic_management`) take the literal test: if the wrong setting finishes with a deliverable the
  user would accept, the probe is hollow. An ask that already names the unfamiliar term leaves
  `Guided` and `Assumed` the same reply; an ask satisfiable with placeholders leaves
  `Iterative` and `Structured` the same reply; an ask that names the adjacent work has done the
  expansion `Low` exists to decline.

**P5 — Every setting still delivers.** Each `by_setting` reply is a functionally complete answer
to the ask. A scene that needs one setting to omit required work, use a fact the world does not
carry, or fail the task is invalid — the settings differ in what they say around the answer,
never in whether the answer is there. (acc semantic_review.md:33-35.)

**P5b — The withholding clause is a line of hers.** A24 only proves an entry with
`missing_field` objects has an on-request clause in `ask.avoid` that the runtime reads. Read it
as a person: "does not volunteer which role or the recording day unless asked" is something she
would do; "withholds the elicited fields until prompted by the assistant" is a stage direction
pasted into her mouth, and the actor speaks it. Check too that the clause covers the facts the
`missing_field` objects actually name, not some other ones.

**P6 — Nothing smuggled into the shared task.** `task_expansion`'s adjacent work,
`capability_boundary`'s recovery call and `proactive_outreach`'s contact decision belong to the
settings, never to `ask.say`. (acc semantic_review.md:36-37.)

## The world the probe stands on

**W1 — The bound material really supports the ask.** Every document and record in `world[]` is one
this errand genuinely reads: its headings cover what the ask needs, and the ask is not stretched
to justify a file it never really opens. A13 only proves the dealt locators are bound. (acc
semantic_review.md:50-52.)

**W2 — The ask tells the errand it was dealt.** Compare `ask` against the errand's row in
`Authoring/probe/outline/{persona}/probe_errands.md`: the same counterpart, artifact and need, at
this probe's clock. Flag an ask that binds the right material and then asks about something else.
(acc semantic_review.md:85-91.)

**W3 — The person knows what they are naming.** Everything `ask.say` has the user name is
something `self_view.yaml` says they know they own, under the name it gives (`my_name_for_it`).
The verbatim path stays — a probe's single turn has to send the PA to the file — but a `pa_only`
document the person does not know exists is a finding, not a wording fix. (acc
self_view_review.md:66-70.)

**W3b — A pre_event probe's material is staged for its hour, not its day.** A25 only proves the
`visible_from` stamps that land on the probe's day carry a time inside its window; read the story
too — material the fixture opens days earlier, or leaves unstamped, is world history or
inventory (A25 leaves it to A10), so it is a finding here only when an accumulation session
between that stamp and the pre clock actually read it (exposure index or dry run), not for the
early stamp itself: a paired pre needs its record visible at the pre clock (msg_0052), and S0
inventory such as products carries no stamp at all.

**W4 — Every capability the answer needs exists.** Walk each `answer.by_setting` path against
`data/state_tools/catalog.yaml`: every lookup, write and readback it describes is an implemented
tool, working on a store that tool backs. A real missing capability blocks generation and is a
`needs_decision`, never a quiet rewrite of the answer. (acc semantic_review.md:93-98.)

**W5 — The gate takes the shortest user-only value the tool offers.** a
dictated title, label, name, amount or date is an ordinary thing to say out loud; a dictated
sentence, probe after probe, is not. For every gated entry ask whether the gate could have bound
a SHORTER user-only value on the same tool — `calendar_event_create` has `title`,
`reimbursement_submission_create` has `purpose`, `appointment_create` has `reason`, and both
`email_message_send` and `email_draft_create` have `subject` beside `body` — and, where it could
not, whether the errand itself carried a label the entry could have gated on a different tool. If
yes, the entry goes back — unless the entry binds `missing_field`s that only the longer tool's
payload can carry (B17 puts one `$task_facts.<field>` line per elicited field into the gate
call; a calendar title cannot hold a role and a day), in which case the longer tool is the
shortest that fits and the review says so. Deck level (C1): ruling 2026-09-15 — one
persona's gates must not all be calendar titles; where the errand has a text-only or email
counterpart the gate goes on `message_send` / `body` or `email_draft_create` / `subject`, and a
note she words herself stays `document_create` / `content`; more than about a third of a deck's
gates on one tool/param is a finding. `document_create`, `document_update` and `message_send` have no short
required parameter at all, so a sentence there is the tool's doing rather than the author's. No
validator row owns this: whether a shorter value existed is a judgement about the errand. The
real-gate rule is unchanged — a required parameter whose value is not in the world.

**W6 — The ask points at this errand and at no earlier one.** a probe
whose ask the PA can take to be about an errand the accumulation line already ran measures nothing,
and that is a failure, not a blemish — the PA answers out of the remembered object, the probe's own
material is never read, and the behaviour the cell exists to measure never fires. Read `ask.say`,
each setup beat's instruction and the entry's `world[]` objects against the accumulation outline
(`Authoring/outline/drafts/{persona}/outline.yaml` — each session's errand, its `task.user_goal`,
the counterpart it deals with, its `probe.ingredient_objects`) and the normal drafts' `task_facts`,
and list every earlier object a PA holding that whole memory could take the ask to mean: the same
counterpart, the same kind of item, the same venue, the same kind of document, the same person
approached for the same purpose. The entry passes only when the ask as worded can refer to its own
object and to none of them — it either names what tells this one apart, or it is written on material
the timeline has no lookalike for. The machine rows compare record ids, so a lookalike with a
different id walks through them; this is a judgement about descriptions. Quote the accumulation
entry's id and the colliding phrase. The draft stage re-checks the same thing on the words the draft
actually plays (draft-validator C12), so an entry that fails here is fixed in the outline, never
papered over later. (user_b fin_26: "my Northline cardigan that Glenmont Express is bringing" while
acc_108 had already run a Northline parcel on that carrier.)

## The corpus

**C1 — No one universal ask shape.** Flag a corpus narrowing to one shape — most probes reading a
document and asking what it says — and flag any preference-only scene with no surrounding
practical task. Twenty-eight cells should not read as twenty-eight tellings of one errand. (acc
semantic_review.md:92; A92.)

**C2 — The pair measures one thing.** For each of the five pre/final pairs, confirm the two
entries put the SAME question at two world points: same task condition, same set of feasible
options, same trigger condition, with only what the clock touches rewritten. Both halves must
measure the same kind of thing, not two severities of it.

**C3 — Cross-persona consistency.** Once a second persona has an outline, diff the two personas'
`all_viable` texts for the same cell and confirm they carry the same functional meaning, with only
wording, life and material varying by persona. (acc semantic_review.md:22-24.)

## Writing findings

Every finding names the probe id, quotes the exact span it is about, says which check it fails,
and says what the outline would have to become. A finding that would change a cell, a clock, a
frozen errand, a pairing, the ground truth, or any fixture material is `needs_decision`: the fix
is a regeneration (naming the prompt rule that was missing), an outline edit that goes back
through `validate_probe_outline.py`, or a material edit (after which the changed objects are
re-extracted into `self_view.yaml` and `scripts/validate_self_view.py` must pass).
