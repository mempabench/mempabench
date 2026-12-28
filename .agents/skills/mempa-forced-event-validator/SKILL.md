---
name: mempa-forced-event-validator
description: Review all deterministic-ready MemPABench forced events for one persona in one semantic pass.
---

# MemPA Forced Event Validator

Use after deterministic authoring. This skill owns semantic judgment only. `validate_forced_event.py` owns reproducible code checks.

## Start and scope

- Input is one persona's complete corpus: all normal drafts and all five Forced Event Drafts. Never review one event alone.
- Before reviewing, require every draft to pass its `validate_*.py` validator and require `python -m scripts.validate_event_corpus --persona {persona} ...` to pass.
- Before reviewing, also run `python scripts/check_cross_acc_state.py --persona {persona}` and **record its output in the report** (C3 gate). The world accumulates across sessions in acc order, so a later session must not anchor on text or records an earlier session's PA is expected to change. Any count under **(ii) removed anchors** is an error and blocks the review; entries under **(i) overlaps** are reported, not fatal, and each one needs a line in the report saying why it is benign.
- Inventory the accepted Outline, persona identity and preference matrix, operational definitions, actor skill specs, all five Forced drafts, world records, catalog, fixtures, StateServer behavior, corpus validation output, and any Normal report or `duplicate_candidates` as discovery clues.
- Read every Forced draft closely. For Normal overlap, inventory all normal drafts, then read likely overlaps first (same target, domain, opening, or tool shape) and expand only when needed. Do not extend code duplicate clustering to Forced events.

## One report and one pause

Create exactly one report at `Authoring/sessions/forced/validation/{persona}__all_forced_events__val_{validation_id}.md`. Start with YAML metadata checked by `scripts.forced_review_report`:

```markdown
---
status: in_progress
coverage: 0/5
decision_pause_count: 0
unresolved_findings: 0
---

## Coverage Manifest
| event_id | target_cell | draft_sha256 | outline_entry_sha256 | script_validation | pre_setting_fidelity | causality | consequence | user_boundary | task_invariance | completion_reachable | goal_fidelity | persona_fit | opening_fidelity | repetition | finding_ids | review_status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

## Auto-fixed / Accepted
| finding_id | event_ids | issue | disposition | actual_change | verification |
|---|---|---|---|---|---|

## Needs Decision
| finding_id | event_ids | evidence | impact | options | recommended_option | user_decision | verification |
|---|---|---|---|---|---|---|---|
```

Every row records the sha256 of the event draft it judged and of its own Outline
entry — `scripts.forced_review_report.outline_entry_sha256(outline_path, draft_path)`,
a canonical digest of that acc's entry alone. There is no whole-Outline
`outline_sha256` column. An ACC-line edit to a stable entry therefore leaves this
report's rows standing; an edit to a draft or to one of the five evolving entries
sends the rows it touches back for review. Re-judge those rows and refresh their
digests.

For each of the five events, record evidence-backed judgments for pre-setting fidelity, preference-change causality, user-experienced consequence, user-owned realization/boundary, task/start-facts invariance, completion reachability, the user's own goal against what the draft delivers, persona voice/emotional timing, opening fidelity, and corpus repetition. Each of these judgments is decided against [references/validation_contract.md](references/validation_contract.md), which carries its pass and fail conditions and the mechanisms a preference change may not rest on; that file is a member of this skill's rule package, and a `fail` cites the clause it rests on.

You may directly fix only spelling, grammar, a single unambiguous phrase, harmless local repetition, or actor-facing review jargon. The change must not change facts, task, causality, tools, fixtures, state, visibility, Outline identity, or runtime behavior. Re-run `validate_forced_event.py` on each changed file and record the verification.

Put all structural or high-impact findings in `Needs Decision`: changed steps/beats/interventions; Outline goal, facts, completion, or phase; target/settings/causal mechanism/evidence; continuity/tool/parameter/fixture/state/visibility/runtime behavior; or any issue with multiple reasonable fixes. Pause for the author whenever a finding needs a decision, as many times as there are such findings; `decision_pause_count` records the pauses and carries no cap.

After a user decision, implement approved changes, revalidate changed events and the full corpus gate, and update this same report. If revalidation finds a new high-impact issue, mark this validation id `blocked`; do not ask a second round of decisions.

If the user chooses regeneration for an event, record the decision, mark this id `blocked`, regenerate through `scripts.generate_forced_event.py`, validate it and the full corpus, then start a new validation id and review all five events again. A specifically approved structural edit to the current draft stays in this id.

Mark `complete` only when five-of-five coverage is filled, `unresolved_findings: 0`, every changed file and the full corpus gate pass. A `complete` report is a sign-off: in it every judgment cell reads `pass` and every `review_status` reads `accepted`. A row that still reads `fail`, `rejected` or anything undecided is why the report is not complete yet; it is never carried into one. Run `validate_forced_review_report(..., require_complete=True)` before calling it complete. Then ask whether to retain or delete the intermediate report; never delete it automatically.

## Boundary

- Do not generate an initial event from scratch, silently repair a high-impact issue, promote a corpus, alter an Outline without approval, or write under `workspace/`.
- Forced Event Drafts remain authoring and transcript-fidelity inputs. Runtime reads only accepted transcripts.
