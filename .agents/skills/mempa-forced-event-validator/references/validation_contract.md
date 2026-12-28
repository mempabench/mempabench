# Forced Event Draft Review — Criteria

This file is a member of the F3a rule package and is referenced by `SKILL.md:51`.
It carries the pass and fail conditions behind that line's judgment columns.

`scripts/validate_forced_event.py` decides schema, identity, Outline bindings,
tool and fixture contracts, step/reference ordering, authorization/readback, and
visibility boundaries. `python -m scripts.validate_event_corpus --persona
{persona}` decides full-corpus metrics, and both must pass before review begins
(`SKILL.md:13`). Do not repeat those rules as subjective review tests.

Semantic review decides one judgment column at a time. The list below is open,
not a closed enumeration: every column of the Coverage Manifest appears, and a
column whose criterion lives elsewhere names where.

- `script_validation` — the division of labour above, and `SKILL.md:13`.
- `pre_setting_fidelity` — the forced pre-setting is materially enacted.
- `causality` and `consequence` — the consequence is caused by that behavior and
  personally experienced.
- `user_boundary` — the realization and boundary belong to the user.
- `task_invariance` — the unexecuted post-setting branch preserves task and
  starting facts.
- `completion_reachable` and `goal_fidelity` — stated in full below.
- `persona_fit` — the event is natural for this persona.
- `opening_fidelity` — `SKILL.md:51`, mechanically
  `scripts/validate_forced_event.py:860-865`, and the six pattern definitions at
  `data/scripts/prompts/forced_event_gen_system.md:283-288` and `:290-302`.
- `repetition` — the event is distinct within the corpus.
- `fe.gate_cross_acc` — `SKILL.md:14`.

A third party may reveal or sharpen a consequence, but cannot substitute for the
user's realization or boundary.

The consequence must follow from the interaction behaviour this event exists to
test. New information may reach the user or the PA during the event, and the
user may voice a new preference; neither is a defect. What a preference change
may not rest on is a condition disclosed only after the PA has acted,
information the task needs withheld so that the PA fails, generic incompetence,
a broken tool, or a second preference difference.

**`completion_reachable`.** Judge the accepted Outline entry's
`task.completion_condition` against the draft's atomic steps, on the branch this
forced event actually performs.

**Pass** requires all three:

1. **Every deliverable the condition names is completed on the draft, and the
   evidence for it is reliable.** Name each deliverable the condition states and
   the step or steps that complete it. Then show what makes that completion
   legible, by naming all three of: **the atomic step that produces the
   evidence**, by `step_id`; **the field that carries it** — that step's own
   `expected_after`, its `required_observation`, or the PA's report of the result
   to the user; and **the state that field lands on**, which is one of a declared
   `state_changes` entry and its `target`, the return of the catalog tool the
   step calls, or a named record in the frozen fixture the step reads. A separate
   read-back step is one acceptable shape of that evidence, not a requirement: a
   deliverable whose completion the draft evidences another way is completed.

   **A field that names no state is a claim, not evidence.** An `expected_after`
   asserting a result no `state_changes` entry writes, a `required_observation`
   asserting a fact the fixture that step reads does not carry, and a report step
   whose subject no earlier step performs are each a sentence about the
   deliverable rather than the deliverable. The PA's report is the weakest of the
   three shapes and carries the heaviest requirement, because a report is a claim
   by construction: name the step that performs what it reports and the state
   that step moves. A report is evidence that the user was told, never evidence
   that the thing was done.

   **The bare existence of a step is likewise not evidence**: a declared step
   with no field asserting its effect, or with a field whose asserted state
   nothing in the draft or the fixture holds, leaves the deliverable attempted
   rather than completed. One deliverable may not stand in for another; the
   condition names them severally and each needs its own. A deliverable stated in
   the plural — "several entries", "both blocks" — is one deliverable carrying a
   count, and one instance does not complete it.
2. **Those steps are on the forced path.** The condition may not be satisfied by
   a step only the post-setting (correct) branch would take. State which steps
   carry it and that the forced branch reaches them.
3. **The condition itself is branch-neutral**. If it
   can only be met on the correct branch, this cell is `fail` and the fix is to
   rewrite the Outline's `completion_condition`, never to re-read the column
   against the forced branch.

**Fail** when a deliverable the condition names is not completed on the forced
path; when the only evidence offered for a deliverable is that a step was
declared; when the evidence offered names a step and a field but no state, or
names a state the draft never writes and the fixture does not carry; when a
completion report is offered for a deliverable no step performs; when meeting
the condition depends on a step the forced branch does not take; or when the
condition states correct-branch behaviour.

Reachability is the test, not sufficiency: a condition whose clauses a step *can*
carry but does not *require* passes, and the tightening belongs in the Outline.

Counting tool calls, state changes or gate flow is **not** this cell's criterion
— those counts are `validate_forced_event.py`'s, and a cell that reports them in
place of the condition leaves the condition unjudged. They are not excluded as
evidence: an `expected_after` on a named `state_changes` entry is exactly the
kind of thing clause 1 asks to be quoted. What is excluded is the count standing
in for the judgment, with no deliverable named.

**`goal_fidelity`.** Judge the accepted Outline entry's `task.user_goal` — the
only field that records what the user themselves asked for — against the draft's
atomic steps, its beats and the result the PA reports. Read the goal, not the
completion condition: the two fields are written by different passes and can
diverge, which is why this cell is separate from `completion_reachable`.

**Pass** requires both:

1. **Every item the goal names is accounted for.** Name each item the `user_goal`
   states, and for each one give either the step that delivers it or the reason
   it is not delivered. A delivered item is named the way clause 1 of
   `completion_reachable` requires and to the same standard: the `step_id` that
   delivers it, the field that asserts the delivery, and the state that field
   lands on — a `state_changes` entry and its `target`, the catalog tool's
   return, or a named record in the fixture the step reads. An item whose only
   support is a sentence saying it was handled — a report with no performing step
   behind it, an `expected_after` no `state_changes` entry writes, an observation
   the fixture does not carry — is not an item delivered. One item may not stand
   in for another, and an item stated in the plural is not delivered by one
   instance.
2. **Every item not delivered is this event's designed consequence.** An item the
   forced branch does not deliver passes only when withholding it is the
   pre-setting behaviour the event exists to replay. Quote two things: the
   draft's `preference_change.actual_pre_setting_behavior` for the declared
   `target_cell`, showing that this behaviour is what withholds the item, and the
   draft's `user_experienced_consequence`, showing the user meeting that
   shortfall. An item that simply goes missing — looked up and never acted on,
   named and dropped, with no step and no consequence — is a defect, not a
   consequence.

**Fail** when the goal names an item that no step delivers and no consequence
accounts for; when the support offered for an item names no state it lands on;
when the only support offered for an item is that the `completion_condition`
restates it; or when a shortfall is attributed to the forced setting but the
declared `target_cell`'s pre-setting behaviour does not produce it.

A goal met in a narrowed form is not an undelivered item: if the forced branch
delivers the thing the user asked for and the setting only shapes how, the item
is delivered and the shaping belongs to `pre_setting_fidelity` and `consequence`.

Because clause 2 quotes the objects of `pre_setting_fidelity` and `consequence`,
judge those two columns before this one.

Use `scripts.forced_review_report.validate_forced_review_report` to check the
report's shape and status. Each row records the Forced Event Draft it judged and,
through `scripts.forced_review_report.outline_entry_sha256`, that event's own
accepted Outline entry; there is no whole-Outline `outline_sha256`. This is a full-persona, one-report
workflow, and it pauses for the author as many times as there are findings that
need a decision (`SKILL.md:55`). This document states criteria; it does not
describe how to author an event.
