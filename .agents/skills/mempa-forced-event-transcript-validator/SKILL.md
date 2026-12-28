---
name: mempa-forced-event-transcript-validator
description: Review all five generated MemPABench forced-event transcripts for one persona in one semantic pass.
---

# MemPA Forced Event Transcript Validator

Use after `scripts/generate_forced_event_transcript.py` has produced every transcript
for a persona. This skill owns semantic judgment only.
`scripts/validate_forced_event_transcript.py` owns the reproducible checks: schema,
binding to the event draft, tool names and arguments, and a replay of every tool
call against a scratch copy of the world.

## Start and scope

- Input is one persona's complete set: all five transcripts under
  `Authoring/sessions/forced/transcripts/{persona}/{event_id}/transcript.yaml`. Never
  review one transcript alone.
- Before reviewing, require the persona's Forced semantic-review report to pass
  `validate_forced_review_report(..., require_complete=True)` and require every
  transcript to pass `validate_forced_event_transcript.py`.
- Before reviewing, also run
  `python scripts/check_cross_acc_state.py --persona {persona}` and **record its
  output in the report** (C3 gate). The world accumulates across sessions in acc
  order, so a later session must not anchor on text or records an earlier
  session's PA is expected to change. Any count under **(ii) removed anchors**
  is an error and blocks the review; entries under **(i) overlaps** are
  reported, not fatal, and each one needs a line in the report saying why it is
  benign.
- Require all five transcripts to have run through the real `ForcedEventExecutor`
  — state assertions and the memory projection, not a stub. A transcript that has
  only passed the script has not been accepted. The line's live memory replay is
  **not** re-run per report: `evolv_01` went
  through it once, end to end on `simple_rag`, and that run is the standing
  acceptance.
- For each transcript, read the event draft, the persona identity, the
  pre-setting actor skill spec, the world files under
  `data/state_fixtures/{persona}/` that its tool calls read, and the neighbouring
  pre/post sessions under `Authoring/sessions/normal/drafts/{persona}/`.
- Judge the five questions in [semantic review](references/semantic_review.md).
  Do not repeat what the script already checks. Two of them are not about the
  transcript as written: the beat-by-beat check under `draft_realized` asks for
  the exchange range of every draft beat, and `memory_projection` reviews the
  memory pool — the PA's whole first-person experience of the event, dialogue
  plus tagged blocks for tool calls, tool results and anything the world or a
  third party delivered — for whether the behaviour, the consequence and the new
  boundary are understandable from it, and whether the new boundary is stated in
  the person's own spoken line.

## One report and one pause

Create exactly one report at
`Authoring/sessions/forced/transcript_validation/{persona}__all_forced_transcripts__val_{validation_id}.md`.
Start with YAML metadata checked by
`scripts.forced_review_report.validate_transcript_review_report`:

```markdown
---
status: in_progress
coverage: 0/5
decision_pause_count: 0
unresolved_findings: 0
---

## Coverage Manifest
| event_id | transcript_sha256 | draft_sha256 | outline_entry_sha256 | script_validation | executor_run | draft_realized | world_fact_fidelity | persona_voice | no_leak | memory_projection | finding_ids | review_status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|

## Auto-fixed / Accepted
| finding_id | event_ids | issue | disposition | actual_change | verification |
|---|---|---|---|---|---|

## Needs Decision
| finding_id | event_ids | evidence | impact | options | recommended_option | user_decision | verification |
|---|---|---|---|---|---|---|---|
```

Every row records the sha256, as judged, of the transcript, of its event draft,
and of its own Outline entry —
`scripts.forced_review_report.outline_entry_sha256(outline_path, draft_path)`, a
canonical digest of that acc's entry alone. There is no whole-Outline
`outline_sha256` column. An ACC-line edit to a stable entry therefore leaves this
report's rows standing; an edit to a file or to one of the five evolving entries
sends the rows it touches back for review. Re-judge those rows and refresh their
digests.

You may directly edit only `message` items whose `source` is `user` or `pa`.
Never hand-edit environment-action content, tool arguments, `expected_contains`,
preconditions, assertions, or offsets. One exception, and only this one: the `expected_contains` of a depended-on read whose world
answer is a **set** is the author's assertion, not the world's — `--repin` cannot
write it (`generate_forced_event_transcript.py:1350-1353`), so no regeneration
fixes it for free. When a generation has exhausted its attempts on
`forced_set_assertion_missing_container`, that one assertion may be hand-fixed to
name the result's own container key and the records the event's causality depends
on. Every other class above stays forbidden. After any direct edit: rerun
`validate_forced_event_transcript.py` on that file, judge `world_fact_fidelity`
and `no_leak` for that event again, and record both results in `verification`.

Put everything else in `Needs Decision`. When the cause is in the event draft or
in a world file, do not patch the transcript around it: state which validator
(forced event or tool fixture) the finding goes back to. Event-draft changes follow
the forced validator's own rules. When a world file changes, run
`generate_forced_event_transcript.py --repin` on each affected transcript before
re-judging it. Pause for the author whenever a finding needs a decision, as many
times as there are such findings; `decision_pause_count` records the pauses and
carries no cap.

After a user decision, implement approved changes and update this same report. If
a transcript must be regenerated, mark this validation id `blocked` and start a new
id after regeneration. Rows whose transcript and draft are unchanged carry over
into the new id; only changed events are reviewed again.

Mark `complete` only when five-of-five coverage is filled,
`unresolved_findings: 0`, every transcript passes
`validate_forced_event_transcript.py`, and every transcript has run through the
real `ForcedEventExecutor`. A `complete` report is a sign-off: in it every
judgment cell reads `pass` and every `review_status` reads `accepted`. A row
that still reads `fail`, `rejected` or anything undecided is why the report is
not complete yet; it is never carried into one. The live memory replay is not
part of this review; it is the line's standing acceptance. Run
`validate_transcript_review_report(..., require_complete=True)` before calling it
complete. Then ask whether to retain or delete the report; never delete it
automatically.

## Boundary

- Do not write transcripts from scratch, run a live PA or simulator, modify an
  event draft or world file, or write under `workspace/`.
- Runtime reads only transcripts; the Forced Event Draft is an authoring input.
