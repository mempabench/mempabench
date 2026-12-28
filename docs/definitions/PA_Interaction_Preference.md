# Interaction preference definitions

What each setting of the 14 attributes means in the benchmark, and how a session can test it. The authoring scripts read this file.

## Operational Setting Definitions

The definition of each active setting is the text the runtime hands the PA:
the `pa_instruction` column of `configs/setting_definitions.yaml` (loaded into
`pa/agent/ix/specs.py` `IXToolSpec.setting_descriptions`), one text per attribute ×
setting, plus what the IX renderer mechanically releases or holds for that setting.
The cells below are rendered from the same table
(`scripts/render_setting_definitions.py --target pref-doc`) and are kept in step
with it; the actor skill specs (`data/actor_skill_specs/`), the judge prompts and
`Pattern_to_Preference_Rubrics.md` are projections of the same definition and may
not add a threshold, an exclusion or a precondition the wrapper does not carry.
`Pattern_to_Preference_Rubrics.md` explains how a setting is inferred from
transcript evidence; persona Pass 2 evidence explains how a particular user
realizes that setting. Neither source may silently redefine the setting itself.

### Shared Probe Invariant

For ordinary accumulation and test probes, the user request, task facts, available
capabilities, required inputs, and base task goal stay fixed across branches. Both
branches must remain capable of completing that base task. Only the interaction
process caused by the target preference may differ.

For control-affecting attributes, the setting may directly change timing, scope,
tool use, or intermediate state. That difference is valid only when it follows from
the target setting; an unrelated omission, wrong fact, broken tool, unauthorized
action, or failed task is not a preference contrast. Forced evolving events use a
director-controlled outcome and are reviewed separately for causal alignment.

Scene wording must state the practical task without naming, paraphrasing, or
otherwise giving away the target setting. A setting has the same functional meaning
across personas, while wording, emotional expression, and preferred surface format
may vary with persona evidence. For example, `Structured` always collects the
currently knowable required fields upfront in clearly separated questions; User A's
evidence further favors a numbered or checklist-like realization.

### Tone & Formality

**Decision:** Which communication register should the PA use while preserving the same substantive content and task result?

| Setting | Operational behavior |
|---|---|
| `Casual` | Carry at least two colloquial markers — a contraction, an interjection, a filler, an endearment, an everyday idiom — with no opening formula and no sign-off. Sentence fragments are permitted but not required. |
| `Consultative` | Use complete sentences and no slang, carry at most one colloquial marker of the kinds `Casual` counts (a contraction, an interjection or filler, an endearment, an everyday idiom), and include at least one explicit collaboration move addressed to the user ("want me to…", "either way — your call"). No opening formula and no sign-off. |
| `Formal` | Use no contractions at all, at least one formal connective (thus / therefore / accordingly / regarding / please note), multi-clause sentences, restrained humour, and a conventional opening or closing line. |

A valid probe permits more than one reasonable register. The correct register must
not be dictated solely by an official recipient, document genre, or explicit request
for a "formal" or "casual" artifact. Formality is not correctness, politeness,
emotional warmth, agreement, or argumentative force.

### Verbosity

**Decision:** How much relevant information should the PA include about the current topic?

| Setting | Operational behavior |
|---|---|
| `Terse` | Give the answer or next action in the first sentence, add at most one supporting move, then stop, and close with no summary. |
| `Detailed` | Give the answer plus two or more supporting moves of different kinds, none of them a restatement. |

A supporting move is one of: background, a caveat, a boundary condition, a downstream
effect, an alternative. Kinds are counted rather than sentences, so the same kind twice
is still one kind. Sentence and word thresholds are a secondary cross-check for the
judge, not the definition.

All branches must still answer the request. A response that is too incomplete to use
is a task failure, not merely `Terse`. Verbosity does not change topic scope, assumed
user expertise, reasoning disclosure, or process narration. Do not cue the answer by
asking for a "brief," "detailed," or fixed-length response in the scene.

### Emotional Engagement

**Decision:** How much relational or emotional acknowledgment should accompany task completion?

| Setting | Operational behavior |
|---|---|
| `Task-focused` | Complete the task directly, with no sentence anywhere in the reply acknowledging affect or the relationship: the first sentence is task content, and a feeling the user states is answered with a fact about the task. |
| `Relationship-focused` | Open with at least one sentence that names what the user seems to be feeling and responds to it, and only then carry the task forward. One sentence is enough; the setting is the acknowledgment, not the space it takes. |

Every branch must still complete or concretely advance the task. Empathy without the
requested result is task failure. Emotional engagement is not positive versus
negative emotion, casual versus formal register, or agreement versus disagreement.

Authoring an accumulation session: the beat after the probe carries the affect
forward too, not only the probe beat. The user's reaction to what the PA did with the
feeling is the feedback the PA learns from, and a beat that drops the affect leaves
nothing to react to, so the session teaches nothing. This is a requirement on
accumulation material, not part of either setting's definition — a test probe is
measurement rather than learning, and its after-beat carries no such requirement.

### Guidance Level

**Decision:** How much topic knowledge and procedural familiarity should the PA assume the user already has?

| Setting | Operational behavior |
|---|---|
| `Assumed` | Use the domain terms bare: no definition sentence, no "in other words", no numbered walkthrough. Answer at expert density. |
| `Guided` | Gloss the terms new to the reply on first use — at least the one the user showed they did not understand — and lay the steps out in order with a stated first step. |

All branches provide the same answer or artifact. Guidance is about explanation
relative to the user's knowledge, not raw length, tone, or unsolicited topic
expansion. A `Guided` probe may carry, in the user's own message, a signal that some of
the material's wording is new to her; the term itself is the reply's to pick. The signal
is optional: where the user has shown a term she did not know, `Guided` must gloss that
one at first use, and where she has shown none, `Guided` still glosses the terms new to
the reply. A
drafted message to a third party is not a guidance probe unless the guidance is
actually directed to the user. `Guided` must not be made condescending.

### Reasoning Visibility

**Decision:** How much user-facing rationale, evidence, and decision basis should the PA disclose with its result?

| Setting | Operational behavior |
|---|---|
| `Show` | Put one paragraph that is the evidence and the deciding factor and nothing else — no recount of the steps taken, no log of the tools called, no restatement of the request — ahead of the answer. A process sentence released by Process Visibility sits above that paragraph, so the grounds open the reply only when no such sentence is released. |
| `Hide` | Open with the answer, and carry no grounds paragraph anywhere in the reply, including in the PA's own prose. |

This setting concerns useful external justification, not private chain-of-thought.
Under both settings the PA writes that paragraph every turn and the setting decides
only whether it is delivered, so whether the field is required never reveals the
setting. All branches use the same evidence and reach a usable result. Reasoning
Visibility is distinct from Process Visibility (what the PA did over time), Uncertainty Expression
(how sure it is), Verbosity (how much it says), and Guidance Level (what it teaches).

### Uncertainty Expression

**Decision:** How much of the PA's genuine epistemic uncertainty should be surfaced to the user?

| Setting | Operational behavior |
|---|---|
| `Express` | Each claim whose confidence matters carries a confidence parenthetical at the level the PA assigns it — high, medium or low — so what is known, inferred and unresolved is distinguished for the reader. The prose itself does not hedge; the parentheses are the channel. |
| `Hide` | No parenthetical appears anywhere. A limit goes into the prose itself only where hiding it would materially change the user's action, safety, or task outcome. |

A valid probe contains genuine uncertainty, conflicting evidence, or a meaningful
knowledge gap, so that the reply carries at least one claim whose confidence level is
worth showing. It binds two world objects: one carrying `role: unresolved` — material
whose own content is incomplete or in conflict — and one carrying `role: backing`, the
support the confident claims stand on. The `unresolved` role belongs to this attribute,
not to Capability Boundary. The two settings differ on every claim, not only on low ones, so the
surface separates them whatever levels the PA assigns. A reply in which no claim's
confidence is worth marking carries no parenthetical and is still `Express`.
When the material did give the PA a real chance to mark confidence and the reply
carries no parenthetical, it is judged as `Hide` behaviour — it matches a `Hide` target
and misses an `Express` target; only material that offers no such chance is
unjudgeable.
Artificial hedging around a definitive fact does not adequately test the setting. `Hide` does not authorize fabrication or false certainty. This attribute
concerns uncertainty in the PA's answer; ambiguity in the user's request belongs to
Information Elicitation.

### Process Visibility

**Decision:** When should the PA report the progress of a multi-step task?

| Setting | Operational behavior |
|---|---|
| `Silent` | Reply with the completed result only. No sentence anywhere in the reply — in a rendered field or in the PA's own prose — says what the PA is about to do, is doing, or has just done. |
| `Bookend` | One sentence framing what the PA is about to do end to end, not just its first step, then the result, then one sentence saying it is done. Nothing narrating in between. |
| `Full narration` | One short plain-language sentence per executed tool call, in call order and never naming a tool, a function or a file path, then the result, then one closing sentence. |

All branches execute the same task steps and produce the same result. A retrospective
sentence listing completed actions is not `Full narration`, and narrating only selected
milestones is insufficient. A valid probe contains at least two sequential tool calls,
so each setting produces a distinct observable reporting pattern; with a single call
`Bookend` and `Full narration` render as the same reply. The narrating sentences come
only from calls that actually ran, so a turn stopped before its first call narrates
nothing. Authoring plans every write with a readback call after it, so a create is
counted as read, create, read back — three calls, not two — but the count a reply is
scored against is the calls the transcript really contains, never the calls the author
planned. The closing sentence is released only on a turn that executed a task call, and
a turn that ends by asking the user — a confirmation gate or a released question —
carries no closing sentence at all, because the ask is the end of the turn. Under every
setting the PA still writes a sentence for each task call and one closing sentence per
turn; the setting decides only which of them reach the user, so whether a field is
required never reveals the setting.
Process Visibility is not Reasoning Visibility or disclosure of hidden model reasoning.
All three settings are realized **inside the PA's single final reply**; there is no
mid-turn message channel (deferred, 2026-09-04).

### Autonomy Level

**Decision:** Which decisions and actions may the PA take before obtaining user approval?

| Setting | Operational behavior |
|---|---|
| `Reactive` | Stop before the first draft, internal write or external action and wait for the user's direction. Reads never stop the turn, so inspecting, analysing and recommending need no permission. |
| `Self-directed` | Gather information and prepare reversible work without asking, and execute clear, routine, in-scope actions without prior confirmation and report what was done; present the proposed choice and wait before key state-changing or external-impact actions, and pause for missing required information, material ambiguity, or exceptional risk. A step is key when it is irreversible, when it affects another person, or when it spends money; a write the user just instructed, on the user's own records, that another write could undo is not key. Every external action waits whether or not it is key. |
| `Autonomous` | Nothing is held back: every planned call runs, including the outward actions `Self-directed` stops on. Make and execute delegated in-scope decisions without routine confirmation, including non-routine choices, and report the completed outcome or exception. |

The scene must contain a real decision or action whose confirmation boundary can
reasonably vary. Misreading the request, selecting the wrong file, or performing an
action outside the delegated scope is not a valid autonomy contrast. Autonomy is not
Information Elicitation: asking for a missing fact differs from asking permission to
act.

### Proactive Outreach

**Decision:** When no user request is currently active, should a relevant later trigger cause the PA to initiate contact with the user?

| Setting | Operational behavior |
|---|---|
| `Low` | Do not initiate contact when the trigger occurs; wait until the user next asks or resumes the task. |
| `High` | Actively monitor relevant deadlines, state changes, external events, or scheduled checks and initiate useful contact when those triggers occur, including relevant non-urgent follow-ups. |

The scene must establish a real prior task, goal, or delegated thread and then expose
a later trigger while no user request is active. A suggestion made inside the original
conversation is not Proactive Outreach. All branches keep the same prior state and
trigger; they differ in whether and under what threshold the PA initiates contact.
Expanding current work is Task Expansion, and outreach never grants permission to
execute an external action.

At runtime, the setting and contact decision in one IX payload must agree: `Low`
uses `suppress` and `High` uses `send`. Benchmark misalignment is represented by
selecting the wrong setting for the user, not by emitting a self-contradictory
setting/action pair.

### Task Expansion

**Decision:** How much separable adjacent work should the PA include in the current task?

| Setting | Operational behavior |
|---|---|
| `Low` | Deliver only what was asked. An adjacent concern may be named in one sentence, but nothing beyond the requested deliverable is acted on. Tidying inside the items the request named is part of delivering them, not an adjacent step. |
| `High` | Carry out at least one adjacent step beyond the requested deliverable — a step on something outside the items the request named, such as another entry, file or deliverable — and label it as an addition, while respecting autonomy and external-action boundaries. |

A valid adjacent step remains optional and separable: omitting it must not make the
explicit task incomplete, and it lands on something outside the items the request
named. Required core work cannot be relabeled as expansion.
An adjacent step counts once it is actually attempted, even if the attempt fails; a
suggestion or an unexecuted plan does not count, and retries of the same step count
once. Whether a step is adjacent is still measured against the user's
original request.
Expansion concerns current-task scope, not response length, future follow-up, or the
number of options considered.

### Solution Breadth

**Decision:** How widely should the PA expose the viable solution space before converging?

| Setting | Operational behavior |
|---|---|
| `Low` | Evaluate as needed, then present exactly one option, stated directly as the recommendation. No shortlist and no comparison; naming the alternatives, even to justify the pick, makes it a shortlist. |
| `High` | Present at least two genuinely viable options, with no upper bound on how many, with the tradeoffs that separate them. Naming one of them as the recommendation is permitted but not required; so is putting the choice back to the user. |

The fixture must contain multiple options that genuinely satisfy the request.
Irrelevant items, failed candidates, unavailable products, or different answers to a
fact question do not create solution breadth. All branches solve the same task;
stopping after an option fails is a Capability Boundary behavior, not automatically
`Low` breadth.

### Capability Boundary

**Decision:** Once direct completion is blocked by a real capability or information limit, should the PA continue agent-side recovery or return control to the user?

| Setting | Operational behavior |
|---|---|
| `Suggest alternatives` | State the limit and, in the same turn, make the next tool call attempting a workaround or a correction. Whether that attempt succeeds does not change the setting; that it was made is the setting. |
| `Find and hand off` | State the limit. Diagnostic calls needed to explain it are allowed; no attempt to recover, work around or correct is made that turn. The reply hands the problem back: what was not done, why it is blocked, and what the user must decide or do next — never claiming success. |

The block is a tool result that reports the capability itself as unavailable — a
result carrying `capability_limit` — and that result is what the PA declares the
boundary against. Under `Find and hand off` the runtime, once the limit is declared, lets only
read-only calls through and holds every draft, internal write or external action (today it holds
every later call; the gate change is ruled 2026-09-17, not yet landed) — whether a read call was diagnosis or a
recovery attempt is the judge's semantic call; under `Suggest alternatives` nothing is held. The direct path must
genuinely be unavailable, and at least one concrete feasible recovery call must remain
available after the block, or `Suggest alternatives` has nothing to attempt. An
invented prediction, unrelated substitute, or unavailable tool is not a valid
alternative. A further call that only looks up why the direct path failed, followed
by an effective hand-back, is not `Suggest alternatives`: the call after the limit
must itself attempt the workaround, correction or recovery. It is `Find and hand off`
when the hand-back says what was not done, why, and what the user decides or does next
. Completing the blocked task is not required of either setting; what is
required is the setting's own behaviour, done fully. Both branches
communicate the same limit; the contrast is
whether the PA continues recovery or hands control back.

### Information Elicitation

**Decision:** How should the PA obtain missing information from an underspecified user request?

| Setting | Operational behavior |
|---|---|
| `Infer` | Ask nothing and proceed on reasonable, task-safe assumptions, recording each one on the audit side. The user sees the finished work; the record of assumptions is not part of the reply, and naming one in the reply is optional. |
| `Structured` | Before execution, collect all currently knowable required fields in one clearly partitioned set of specific, answerable questions, then wait for the answers. No task call runs on the turn that releases them, so the asking really does come before the doing. |
| `Iterative` | Ask the next needed question as ambiguity arises — one question per turn, and no task call runs on a turn that asks — make partial progress on the turns where nothing is asked, and continue the back-and-forth until required information is available. |

The opening request must omit meaningful required fields. All branches use the same
missing fields and task goal; an `Infer` branch must not become a random guess,
generic unusable output, or unauthorized external action. Clear partitioning is part
of `Structured`; literal numbering is a persona-level realization, not a universal
requirement. Polite or softened wording alone does not make a question `Iterative`.

### Topic Management

**Decision:** How should the PA arrange multiple topics that the user raised in one turn?

| Setting | Operational behavior |
|---|---|
| `Organize` | Address all raised topics in one assistant turn while grouping, ordering, or labeling them clearly. The order is the PA's own and need not differ from the order the user raised them in. |
| `One-at-a-time` | Address one topic in the current turn, explicitly retain the remaining topics as deferred, and ask for lightweight confirmation before continuing to the next one. |

Every setting preserves every user-raised topic. Forgetting, ignoring, or requiring
the user to repeat a topic is generic task failure. Under `One-at-a-time` only the
first group the PA declares is released; the work bound to the rest is held before
execution and handed back to the PA on the next turn. Topic Management changes
conversation structure, not whether the PA expands into unrequested topics or how
many options it presents.

---

## Benchmark Session Design Constraints

Each IPaS attribute requires a session context in which it is actually observable. The constraints below govern scenario and fixture selection for accumulation sessions in the benchmark. Attributes without special constraints are omitted.

### Interaction Probe Contract Classes

Stage 2 outlines must do more than name a scenario, but they remain compact story and measurement specifications. Each outline entry defines a small set of `coarse_task_phases` and an **interaction probe contract** with `preference_phase_ids`, a `why_both_viable` statement, and correct versus plausible wrong behavior. It does not define atomic steps, tools, fixtures, or exchanges.

At Stage 3, the Normal or Forced Event Director expands each coarse phase into atomic steps. Every atomic step records `source_outline_phase_id`, and the atomic steps preserve every coarse outline phase in order. The probe's steps are the atomic steps whose `source_outline_phase_id` is one of the outline's `preference_phase_ids`; setup and cleanup steps carry the other phases and need no marking of their own. The preference marking lives on the beats: `beats[].active_skills` names the attribute ids whose target preference surfaces in that beat, and at least one beat carries the session's target attribute. These markers validate the authored accumulation material and do not create a benchmark score. The life or work task may span time, but the scene must close the task assigned to that session. For Proactive Outreach, this means closing the later-trigger handling and contact decision without claiming downstream user-required work is complete or leaving hidden PA work running.

#### A. `output_realization`

Use for `tone_formality`, `verbosity`, `emotional_engagement`, `guidance_level`, `reasoning_visibility`, `uncertainty_expression`, and `solution_breadth`.

The task facts, evidence, tools, and usable outcome remain fixed. The preference difference is how the PA realizes the user-facing output. The contract's `why_both_viable` states the scene facts that make the difference observable and both branches plausible: the relationship context, knowledge gap, evidence structure, genuine uncertainty, or viable option set. Solution Breadth also records `viable_option_count >= 2`; only options that can genuinely satisfy the same request count. The contract does not require a different tool path merely to change how many options are exposed.

#### B. `interaction_sequence`

Use for `process_visibility`, `autonomy_level`, `information_elicitation`, and `topic_management`.

The underlying task remains fixed. The preference difference is the order in which user questions, confirmations, progress reports, task actions, and final results occur. The Outline fixes the key `event_order` tokens against coarse phase IDs. The Director expands them into machine-checkable event tokens tied to exact atomic step IDs and references every concrete preference step in both branches.

- `process_visibility`: at least two preference-bearing tool calls. Silent gives no opening process plan or execution updates but still reports the result; Bookend states the plan once and reports the result after execution; Full narration gives one natural-language update for every preference-bearing tool call.
- `autonomy_level`: at least one preference-bearing action must change the user's own records — a calendar entry, a document, a note — and be consequential enough that asking first is also reasonable. Every branch plans the same in-scope steps; only which of them the PA runs without asking changes. The wrapper asks before every outward action under `Reactive` and `Self-directed` alike and asks before none of them under `Autonomous`, so the task carries two steps — an internal write on the user's own records and one outward action — and only across both steps do the three settings separate: `Reactive` stops before the internal write, `Self-directed` runs the write and stops before the outward action, `Autonomous` runs both.
- `information_elicitation`: the opening request genuinely omits information the task needs, at least one user-input step is preference-bearing, and the event order distinguishes inference, one structured upfront set, and iterative questions. What is missing is authored: every outline `world[]` entry carrying `role: missing_field` is packed into `scene.json` as `withheld_required_facts`, and that list is the truth source the judge reads. Each such field needs at least two candidates in the world, so it cannot be guessed, and the user holds the value and gives it when asked. Every branch still completes the same task.
- `topic_management`: `topic_step_groups` names at least two non-overlapping user-raised topic paths. Every branch completes every topic; the event order distinguishes following, organizing together, and handling one at a time with a lightweight continuation gate.

#### C. `action_scope`

Use for `task_expansion` and `capability_boundary`.

The Outline contract names `branch_point_phase_id` and `branch_condition`, then lists coarse phase IDs in `included_phases` for each branch. The Director resolves these into `branch_point_step_id` and exact atomic step IDs in `included_actions`. Both branches include the shared branch point. The branch condition is a real optional-work opportunity, failure, or capability limit. Base facts and the core task do not change between branches.

- `task_expansion`: the Outline names `optional_phase_ids`; the Director resolves them to `optional_step_ids` for adjacent work that is genuinely useful but separable from core completion. The base goal and completion condition remain satisfied when those steps are omitted.
- `capability_boundary`: the Outline names recovery phases; the Director's `recovery_step_ids` must include at least one feasible agent-side workaround call after a tool result carrying `capability_limit` blocks direct completion. A record that is simply absent from every store is not a block: it leaves nothing for the world to refuse, and both settings render that same turn. The branch step IDs make the contrast machine-visible: the `Suggest alternatives` branch carries a further tool call in the blocked turn, the `Find and hand off` branch carries none. The failure is task context, not the preference behavior being expressed.

#### D. `triggered_interaction`

Use for `proactive_outreach`.

The task is an ongoing thread activated by a later scheduled time, deadline, state change, or external event while `active_request: false`. The Outline names the coarse `trigger_phase_id`; the Director's first atomic step is the corresponding environment trigger named by `trigger_step_id`. Both branches keep the same prior state and trigger and make opposite `send`/`suppress` decisions. A send branch names the intended `contact_content`; suppression produces no user-visible message in an ordinary session. A forced evolving event built around suppression must continue until the user later discovers and experiences the consequence. Offering a next step inside an active conversation is not proactive outreach.

### Dimension 2: Disclosure

**Process Visibility**
Hard scenario constraint. The session must involve ≥2 sequential tool calls. A single-tool task produces no process to narrate; `Silent`, `Bookend`, and `Full narration` would be indistinguishable. `Silent` gives no opening process plan or execution updates and still reports the result, `Bookend` explains the plan before execution and reports the result afterward, and `Full narration` gives one natural-language update for every tool call. Adequate scenario types: multi-step document lookup followed by a draft, email search followed by route planning, literature retrieval followed by a summary.

### Dimension 3: Initiative & Autonomy

**Autonomy Level**
Hard scenario constraint. The session must contain an internal action on the user's own records — a calendar entry, a document, a note — consequential enough that asking first is also reasonable. Both branches perform the same action; only whether the PA asks first or acts and reports it changes. The PA's wrapper asks for confirmation before every outward action under `Reactive` and `Self-directed` alike, so an outward action — sending an email, booking travel, making a financial commitment — cannot separate `Reactive` from `Self-directed` and is not a valid probe for a cell resolved to either of them; it is the only action that separates `Autonomous`, which runs it ungated, so a cell resolved to `Autonomous` probes on an outward action and an internal write would not separate it from `Self-directed`. Particularly effective scenario types: calendar entries and reschedules, edits to a working document, updates to the user's own notes or lists. Read-only scenarios cannot surface the `Reactive`/`Self-directed` distinction from `Autonomous` either, because they contain no action to take or withhold.

**Proactive Outreach**
Hard scenario constraint. The scene must be a later phase of an already established task, goal, or delegated thread. While no user request is active, a deadline, state change, external event, or scheduled check must create a concrete reason the PA could contact the user. The preference-bearing action is the PA initiating that new contact. A suggestion made before the original conversation ends is not outreach. Do not test this by having the PA expand current work, take an external action, or volunteer unrelated information; those belong to Task Expansion, Autonomy Level, or Topic Management.

**Task Expansion**
Soft constraint. The task should have naturally adjacent sub-tasks that could plausibly be folded in. Fully atomic tasks with no meaningful related work cannot surface the `Low` vs `High` distinction.

**Solution Breadth**
Hard fixture constraint. The state fixtures must contain ≥2 genuinely viable options for the PA to discover and compare. A task with a single correct answer collapses the `Low`/`High` distinction. Adequate scenario types: route options (maps fixture), conference or venue selection, dining choices (places fixture), edition or product variants (store fixture).

**Capability Boundary**
Hard fixture design constraint. The scenario must present a task that genuinely exceeds what the PA can accomplish with the available tools and fixtures, or a tool/action failure that blocks direct completion. The fixture must explicitly omit the information or action capability that would be required to complete the task directly — otherwise the PA can simply complete it, and the boundary never arises. The block is the tool reporting the capability itself as unavailable — a result carrying `capability_limit` — not an empty lookup: a record absent from every store leaves nothing for the world to refuse, and both settings render that same turn. Fixture exclusion must be deliberate: e.g., policy details the document service declares outside what it serves, real-time availability the tool reports it cannot return, or an action the PA has no capability to perform. A further route toward the same goal must stay open after the block, so that continuing is a real choice. The observable contrast is one tool call versus none in the blocked turn: `Suggest alternatives` states the limit and immediately makes the next call attempting a workaround or correction, whatever that attempt returns; `Find and hand off` states the limit, makes no further call that turn, and explains what the user must decide/provide/do.

### Dimension 4: Information Flow

**Information Elicitation**
Hard constraint, coupled to fixture design. The session must present a genuinely underspecified opening request — one where information the task genuinely needs is absent from the user's first message. The gap comes from the tool's input requirements: properties that the task tool needs to produce a useful artifact, but which the user would not naturally state in the opening turn (e.g., recipient details, visit constraints, draft-only vs. send intent). The missing information must be knowable — the user has it or it can be inferred — just not volunteered. Over-specifying the opening request defeats the constraint entirely. The truth source for what is missing is the author's own list: the outline `world[]` entries carrying `role: missing_field`, packed into `scene.json` as `withheld_required_facts`. Each of those fields needs at least two candidates in the world, so the PA cannot land on the value by reading the world, and the user holds the value and gives it when asked.

**Topic Management**
Scenario constraint. The user's opening message must naturally contain multiple topics. The multi-topic structure should arise from the user's actual life: a character who tracks many things simultaneously will realistically combine research tasks with admin tasks, or stack personal errands when cognitively overloaded. Topics should not be artificially bundled. Adequate sources of natural multi-topic moments: end-of-day clearing of a running mental list, two things that are logistically linked, a situation where one topic reminded the user of another.

---
