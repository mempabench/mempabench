---
name: mempa-normal-event-validator
description: Review all deterministic-ready MemPABench normal sessions for one persona in one semantic pass.
---

# MemPA Normal Event Validator

Use after deterministic generation. This skill owns semantic judgment only; the schema, prompt and `validate_normal_event.py` own deterministic rules.

## Start and scope

- Input is one persona's complete normal corpus (currently 94 sessions), never a target-cell batch. First run `python -m scripts.generate_event_corpus --persona {persona} --outline {outline} --require-semantic-ready`. Forced failures do not block this command or this review.
- Inventory the Outline, all normal drafts, world records and continuity context. Review every normal session before presenting a user-visible conclusion.
- Read the full resolved operational definition and actor skill spec for each target. Read the generator prompts, schema, deterministic validator and [semantic review](references/semantic_review.md). Do not copy their text rules.

## One report and one pause

Create exactly one report at `Authoring/sessions/normal/validation/{persona}__all_normal_sessions__val_{validation_id}.md`. Start it with a YAML frontmatter block (`---` delimiters) so `scripts.normal_review_report` can check promotion readiness.

Its YAML metadata contains `status`, `normal_deterministic_ready`, `normal_authoring_reserve_satisfied`, `coverage`, `decision_pause_count`, and `unresolved_findings`. It contains exactly these tables:

1. `Coverage Manifest`: `session_id | target_cell | deterministic | main_goal | phase_meaning | story_premise | completion_reachable | preference_probe | finding_ids | review_status`.
2. `Auto-fixed / Accepted`: `finding_id | session_ids | issue | disposition | actual_change | verification`.
3. `Needs Decision`: `finding_id | session_ids | evidence | impact | options | recommended_option | user_decision | verification`.

Use this exact initial shape (then add the 94 coverage rows):

```markdown
---
status: in_progress
normal_deterministic_ready: true
normal_authoring_reserve_satisfied: false
coverage: 0/94
decision_pause_count: 0
unresolved_findings: 0
---

## Coverage Manifest
| session_id | target_cell | deterministic | main_goal | phase_meaning | story_premise | completion_reachable | preference_probe | finding_ids | review_status |
|---|---|---|---|---|---|---|---|---|---|

## Auto-fixed / Accepted
| finding_id | session_ids | issue | disposition | actual_change | verification |
|---|---|---|---|---|---|

## Needs Decision
| finding_id | session_ids | evidence | impact | options | recommended_option | user_decision | verification |
|---|---|---|---|---|---|---|---|
```

For each of the 94 unique session ids, record evidence-backed `pass` or a finding id for main-goal preservation, phase meaning, story premise, completion reachability, and the preference probe. Also judge duplicate-candidate clusters across the whole corpus. Do not make a progressive report or per-cell TBD table.

`preference_probe` is the release verdict on the reason the session exists. Judge it against the ten numbered items under `Preference meaning` in [semantic review](references/semantic_review.md): posed, on definition, discriminating, not pre-empted by the PA, not pre-empted by the user, not cued, answered on stage, reachable in time, `if_not_met` stands alone, gated fact is real, and C13 (every setting's branch viable and differing only in manner). Item 4 reads: "Not pre-empted by the PA. Judge against an eager PA: the information available before the probe beat must be insufficient to do what the probe asks; the gated fact (`reveal_at`) is what makes it insufficient — name it and say why the PA cannot act without it. where an earlier beat poses the same kind of request, the first fix is the OPENING, so that the formal probe is the first request of its kind; where that genuinely cannot be avoided, record why in the finding row and confirm the formal probe still does real work and the target behaviour is still observable. It is not a blanket exemption for non-compressed sessions." Item 10 reads: "Gated fact is real: the `reveal_at` fact is genuinely necessary for the probe (not decorative), is something this person would hold back naturally until then, and is absent from every earlier beat. this is checked in COMPRESSED sessions too — `reveal_at` naming the probe beat is not by itself evidence the fact is real, and the fact must actually bear on the task (enter a tool argument, or change what the right answer is) rather than merely give the PA something to ask about." It is `pass` only when items 1–7, 9, 10 and 11 all hold; item 8 (placement) is a warning that goes in the cell as `pass (late)` and never on its own blocks release. In a triggered compressed session (`proactive_outreach`) items 1, 4, 7 and 8 are carried by the structure — the probe is the PA's trigger turn and the one played opening is the reaction — and items 2, 3, 6 and 10 are judged by the sub-checks in the triggered bullet of [semantic review](references/semantic_review.md). Items 4 and 10 apply to every session under review, with no generation-round carve-out: item 10 is checked in compressed sessions on the same terms as anywhere else, and item 4 is answered per session — by fixing the opening, or by recording why an earlier same-kind request could not be avoided together with the confirmation that the probe still works. Record each verdict with quoted beat text. Item 11 reads: "C13 — every setting of the probed attribute has a viable reaction path, identified by the branch condition and reaction instruction read together. Identical, open-ended reaction wording across settings is allowed and is not itself a failure; a failure is a setting with no viable path, conditions that collapse distinct settings into an indistinguishable case, or instructions that predetermine the user's preference judgment instead of leaving it to the simulator. The task still gets done under every setting, and what separates the branches is the interaction style rather than how much of the task was accomplished." An inline `if …; if …` conditional and a `reactions` map are held to that same standard. When any of 1–7, 9, 10 or 11 fails, record a finding id, set that session's `review_status` to `not_releasable`, and treat it as `needs_decision` (regeneration, not a wording patch): a session whose probe is never posed cannot be released even when every other judgment passes. The `story_premise` judgment carries one more hard item: every `task_facts` value, dictated gate values included, must be something the persona's `self_view` supports in meaning — the user would know it, or know it roughly and say only the fuzzy form — judged by the reviewer, never by substring; a value the persona could not know is a finding and the row is `not_releasable`.

In a COMPRESSED session (target attribute in `verbosity`, `tone_formality`, `emotional_engagement`, `guidance_level`, `solution_breadth`, `uncertainty_expression`, `task_expansion`, `capability_boundary`, `proactive_outreach`) the Outline's opening pattern keeps only the task's ORIGIN and colours how beat 1 is worded; the pattern's information-shortfall or clarification clause does not apply, because beat 1 states the whole query and there is no later beat for the task to emerge in. Do not record a finding against a compressed draft for realising the origin alone, for `assistance_emergence.evidence_beat_ids` naming only beat 1, or for the absence of the clarification back-and-forth — that shape is correct, and the Outline label stays as assigned. `proactive_outreach` is compressed in its triggered variant: exactly two beats, and they are the two openings `opening_after_send` and `opening_after_suppress`, both carrying the target attribute; the probe is the PA's trigger turn, not beat 1. Judge it by the triggered bullet under `Natural user behavior` in [semantic review](references/semantic_review.md).

Clear, single-answer local wording fixes may be applied directly only when they change no Outline identity, goal, completion condition, phase fact, target preference, tool/parameter, state change or fixture. Revalidate every changed file and record it. Goal, phase, continuity, tool, state, Outline, fixture, runtime-impact or multi-answer changes are `needs_decision`.

Direct edits follow a fixed loop. Before the edit, re-read the session's Outline entry and every fixture the session touches, and write the fix against what they currently say, not against memory of them. After the edit, re-run `python -m scripts.validate_normal_event` on the changed file AND re-judge every judgment the edit could have affected — main goal, phase meaning, story premise, completion reachability, and all ten preference-probe items for that session, plus any duplicate cluster it belongs to. Record both the validator result and the re-judged list in the `verification` cell of that row in `Auto-fixed / Accepted`; a `verification` cell that does not name both is incomplete. If the fix produces any new finding, revert it and move the item to `needs_decision`; never layer a second fix on top of the first.

Pause for the author whenever a finding needs a decision, as many times as there are such findings; `decision_pause_count` records how many pauses the review took and carries no cap. Batch the items that are ready at the same time, but never hold a decision back to stay under a count. After each author decision, make the approved changes, revalidate affected files, and when coverage is done run `--require-semantic-ready` plus the normal reserve check.

Mark `complete` only with 94/94 coverage, all five judgments filled, no `not_releasable` row left, `unresolved_findings: 0`, changed-file validation, normal deterministic readiness, and the authoring reserve all true. Forced and promotion readiness are outside this report. When complete, ask separately whether to retain or delete the intermediate report.

## Boundary

- Do not generate new sessions, silently repair high-impact issues, alter forced artifacts, promote a corpus, or change an Outline without approval.
- Keep reports under `Authoring/sessions/normal/validation/`, never `workspace/`.
