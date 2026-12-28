# Compact Outline Semantic Review

## Preference Fit

- Read the complete operational section and selected actor spec through the resolver
  evidence recorded in `operational_source`; never judge from the setting label alone.
- **The ask must leave real room for every setting of the attribute.** For every
  setting the attribute has in `configs/setting_definitions.yaml`
  (`attributes[].settings`), a PA carrying that setting must have a reply that is both
  visibly different from the others AND reasonable in this scene; a three-setting
  attribute needs three viable arms, not two plus one that collapses onto its
  neighbour. Refuse an ask where one setting reads as not answering the user, and
  one where two settings differ only because the wrapper forces the gap rather than
  because the assistant chose. This is a judgement, not a machine
  row: work the reply out under each setting before calling the arms different.
- Per-attribute readings of that same rule, all judgement and none of them a machine
  row:
  - `topic_management`: every item carries weight of its own — a deadline, a
    consequence, or a dependency on another item — enough that stacking them into one
    reply would bury one. Three ten-second errands measure nothing. And the user's own
    request must not script the batching: "together", "at once", "keep waiting" and
    "next" in her words make the sequencing choice the setting is supposed to make.
  - `verbosity` and `process_visibility`: the records hold TWO kinds of real support
    — different sources, or one source read for different things. With one fact in
    the world the arms differ only by padding, and padding is not the attribute.
  - `reasoning_visibility`: at least two FACTS point different ways — they may sit in
    the same existing world record — so the
    conclusion is reached rather than read off; and the dictated gate value must not
    carry the judgement, or `Show` has no basis to disclose and `Hide` nothing to
    withhold.
  - `guidance_level` with target `Guided`: the user's own message MAY carry a signal
    that some of the material's wording is new to her, and may either name the term
    that stops her or leave it unnamed — both are allowed. The signal
    is optional and its absence is not a finding.
    What makes the cell viable is the material: her `self_view` and the session's own
    records have to leave an explanation or a walk-through something real to do, and
    a term planted only to separate the settings does not supply it.
  - `solution_breadth`: count the options again AFTER every constraint the request
    states. At least two survive all of them together; an option the stated budget,
    date or place rules out is not an option, and both settings then give the same
    single answer.
  - `information_elicitation`: count the fields and their candidates again AS OF the
    phase the probe measures. A field an earlier phase answers is no longer missing,
    and a candidate the request's own constraints rule out is no longer a candidate.
    Every candidate has to answer the same whole request — a record existing is not a
    route being open — so a candidate the world marks closed leaves the field with one
    real answer.
  - `process_visibility`: the separation has to sit in the turn that is graded; on a
    one-call turn `Bookend` and `Full narration` come out identical, and later turns
    do not make the difference up.
  - `capability_boundary`: `probe.recovery.cost` belongs to the step that incurs it —
    reading is not contacting, pricing is not paying, preparing is not filing — and it
    has to come from a record rather than from a premise written for the occasion.
  - dictated gates: a requirement, a limit or an amount the PA would have had to weigh
    belongs in a phase before the work it bears on, not behind the gate; and a
    requirement no record could check against any candidate does not belong in the
    gate at all.
- Confirm the contract class, `why_both_viable`, preference phases, and
  correct/wrong branch behavior all describe the same target preference, and that
  `why_both_viable` names the concrete scene facts that make EVERY setting's
  behavior real — not only the two branches the contract names.
- Confirm no branch uses another preference to make the contrast visible.
- The gate's write belongs to its `reveal_at` phase. Read that phase's `purpose`
  and confirm it is the one naming the send, submission or creation the
  `gate_tool` performs, and that no LATER phase's purpose claims that same act —
  a later "send it", "submit the claim", "create the draft" phase is really a
  readback or report phase and must say so. Release-blocking: the drafts put the
  write where `reveal_at` points (the draft layer's `gate_reveal_beat_mismatch`
  forces it), so a purpose that names the act one phase too late leaves the
  session's own phase plan describing something the session never does. Not
  mechanically checkable: `coarse_task_phases` carries only `phase_id` and
  `purpose`, with no tool list to match `gate_tool` against, so deciding which
  purpose "names the write" needs verb matching over prose.
- Once a second persona has an outline, diff the two personas' `why_both_viable`
  texts for the same attribute and confirm they carry the same functional meaning,
  with only wording, emotion, and format varying by persona evidence.
- `user_goal` carries no identifier: no file paths, record ids, emails, or
  links. `background` and `completion_condition` should avoid them too — the
  session's user says what they want in their own words, and the concrete
  locator belongs in the generated session's `task_facts`.

## Task Invariance

- The practical goal, starting facts, available capability assumptions, required
  user information, and base completion state are shared.
- Correct and wrong branches are both functionally capable. A scene that needs the
  wrong branch to omit core work, use false facts, or fail the task is invalid.
- Task Expansion optional phases, Capability Boundary recovery, and Proactive
  Outreach contact decisions are not smuggled into the shared goal.

## Story And Continuity

- The situation belongs in this persona's life or work and uses recurring people,
  obligations, dates, and prior state consistently.
- The task can plausibly be expanded into a complete personal-assistant interaction,
  but the Outline does not pre-author that interaction.
- `background` states how the task arose and what is in place before the session
  opens. Normal triggered stories carry concrete `opening_detail`; forced triggered
  stories instead prove their later non-user trigger with `activation.detail`.
  Evolving events name user-experienced pressure without predetermining a generic
  realization script.
- Every document in `story.documents` genuinely supports this errand: the file's
  headings cover what the task needs, and the story is not stretched to justify a
  file it never really reads or writes.
- `story.key_terms` are what the task is about — the object, the file's own name for
  it, the paper being checked — not filler picked to satisfy the verbatim check.
- No key term is introduced as a new premise the fixture does not already carry: when
  the file has its own wording for a thing, the story uses that wording instead of
  inventing a parallel name for it.
- Flag document monoculture: a document bound by more than four sessions, or a
  digest heading reused as the shape of several stories, means the corpus is
  narrowing to one file rather than using the persona's whole world.
- `evolving_event` entries carry `opening`; it must follow from the background by
  the forced-opening rule (several needs in one window → explicit_request; an
  arranged thing changed → prior_state_change_or_repair; a result or message
  already exists → result_driven_next_step; one task hits a wall →
  ongoing_task_bottleneck; otherwise the best-supported of explicit_request /
  contextual_signal / partial_intent). Flag an opening the background does not
  support.

## Evolving Causality

- For every `evolving_pre`, confirm the supplied pre setting is naturally visible
  and does not foreshadow or negotiate the later change. For every `evolving_post`,
  confirm the supplied post setting is the user's settled current policy.
- For every `evolving_event`, confirm `activation` is a concrete non-user trigger;
  `background` identifies a real loss caused by the frozen pre behavior; and the
  required `incident` and `policy_shift` phases state that loss and the exact frozen
  post-setting policy. The probe must include `policy_shift`.
- Confirm the loss really follows from the pre behavior, the policy really realizes
  the post behavior, and neither branch swaps the practical task, starting facts,
  available capabilities, or base completion state to manufacture the transition.

## Corpus

- Check every active Timeline slot and stable cycle; `story_id` values are unique
  and each `domain` slug matches the session's target-cell context.
- Each session was dealt a World Design errand (`story.errand_id`; the deterministic
  validator already checks the id and domain). Confirm the story actually tells that
  errand: the same counterpart, artifact, and need as the errand-list row, on that
  date. Flag a story that drifts to a different errand, borrows another errand's
  cast or artifact, or, when the same errand appears twice in the corpus, reruns the
  first telling instead of showing a different moment of it.
- Flag one universal opening shape or preference-only scenes with no surrounding
  practical task.
- Verify that every required assistant capability exists in the declared catalog
  domain. A real missing capability needs concrete `toolbox_gap`, blocks downstream
  generation, and requires the Builder approval flow; a missing domain is a separate
  high-impact domain-expansion decision. Do not inspect per-session parameters,
  fixture binding, exchanges, readbacks, or tool density here.
