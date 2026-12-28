---
name: mempa-probe-draft-validator
description: Review all machine-ready MemPABench probe drafts for one persona in one semantic pass (C1–C12).
---

# MemPA Probe Draft Validator

Use after `scripts/generate_probe_session.py` has produced every probe draft for a persona.
This skill owns semantic judgment only (rows C1–C12, whose pass/fail conditions are defined
once in `data/scripts/prompts/probe_semantic_system.md`, the rubric).
`scripts/validate_probe_session.py` owns the reproducible rows B1–B23 and the dry run.
**No model judges C1–C12**: the reviewer is this skill, run on **Opus only**
— never a sonnet/haiku subagent, never an OpenRouter call.

## Start and scope

- Input is one persona's complete probe corpus: every draft under
  `Authoring/probe/drafts/{persona}/{probe_id}/{probe_id}.yaml` the frozen deck names
  (`Authoring/probe/outline/{persona}/errand_deal.yaml`, 33 ids). Never review one draft alone;
  a parked probe (no draft yet) is listed in the manifest as `parked` with the design item that parks it.
- Before reviewing, require the outline to pass `python scripts/validate_probe_outline.py --persona {persona}`
  and every draft to pass the machine rows:
  `python scripts/validate_probe_session.py --session <draft> --report <dir>/validation.json`
  (no semantic flags). A draft the machine rows fail is not reviewed; it goes back to generation.
  The report's `judge_findings` list never fails a draft: it holds B19's two record-only rows — the
  ask's `avoid` naming the target's own surface, and the acc marker list finding no asking verb in
  the ask (`preference_beat_probe_off_definition`). Read them as leads for C8 and the avoid
  judgement, not as verdicts: a plain ask the attribute still shows on passes C8 with the finding
  standing.
- For each draft, write its bundle — the same JSON a model would have read — with
  `python scripts/validate_probe_session.py --session <draft> --semantic-input-out <dir>/semantic_input.json`
  and read it whole: `user_instruction`, `beats`, `scenario`/`task`/`life_context`, `steps`, `clock`,
  `world` (with `record_body` / `document_text` / `named_rows`), `task_facts`, `ask`, `answer`,
  `other_attributes`, `pair`, `trigger`, `self_view_entries`. Also read the draft file itself, the
  outline entry, the bound material under `data/state_fixtures/{persona}/` and the probe's `fixture/`
  overlay (a paired final reads its PRE's), and `data/state_fixtures/{persona}/authoring/self_view.yaml`.
- Judge the twelve checks in [semantic review](references/semantic_review.md). Do not repeat what the
  script already checks. C12's sources are not in the bundle: open the accumulation outline
  `Authoring/outline/drafts/{persona}/outline.yaml` and the persona's normal drafts beside it.

## Verdicts go through the script

For every reviewed draft write `<dir>/semantic_verdicts.json`: a JSON array of exactly twelve objects,
one per check id, in the shape the script parses (`check_id`, `verdict` = `pass` | `fail`, `quote`,
`reason`; C5 carries `quote_background` and `quote_self_view` instead of `quote`). Then ingest it:

```bash
python scripts/validate_probe_session.py --session <draft> \
  --semantic-verdicts <dir>/semantic_verdicts.json --report <dir>/validation.json
```

That rewrites `validation.json` with the machine rows plus the twelve verdicts, so each draft's
verdicts are kept beside it as the record of this review.

## One report and one pause

Create exactly one report at
`Authoring/probe/validation/{persona}__all_probe_drafts__val_{validation_id}.md`, with YAML
frontmatter checked by `scripts.probe_review_report.validate_probe_review_report`:

```markdown
---
status: in_progress
coverage: 0/33
decision_pause_count: 0
unresolved_findings: 0
---

## Coverage Manifest
| probe_id | cell | draft_sha256 | machine | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | C10 | C11 | C12 | finding_ids | review_status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

## Auto-fixed / Accepted
| finding_id | probe_ids | issue | disposition | actual_change | verification |
|---|---|---|---|---|---|

## Needs Decision
| finding_id | probe_ids | evidence | impact | options | recommended_option | user_decision | verification |
|---|---|---|---|---|---|---|---|
```

`draft_sha256` records the sha256 of the draft file the row judged. Every C cell is `pass` or a
finding id with the quoted text in the finding. `review_status` is `accepted`, `not_releasable` or
`parked`.

You may directly edit nothing in a probe draft. The active beat's `user_instruction` and `avoid`
are the outline's verbatim (B9); `scenario`, `task`, `life_context`, `entry_condition`, `if_not_met`, `purpose`
and `required_observation` are generated prose, and a wrong one means the generator prompt lacks a
rule — a finding, not a patch. Every finding is `needs_decision`: regeneration (with the rule that
was missing named), an outline edit (which goes back through `validate_probe_outline.py` and its
own review), or a material edit (after which the changed objects are re-extracted into
`self_view.yaml` and `scripts/validate_self_view.py` must pass). Never change a validator row or its
prompt text to make a draft pass; write the case up for the author.

Pause for the author whenever a finding needs a decision; `decision_pause_count` records the pauses.
After a decision, regenerate or edit as approved, re-run the machine rows on each changed draft,
re-judge every check for it, refresh its row, and ingest its verdict file again.

Mark `complete` only when every dealt probe is `accepted` or `parked` with the author's item named,
`unresolved_findings: 0`, and every accepted draft's `validation.json` carries its twelve `pass`
verdicts. Then ask whether to retain or delete the report; never delete it automatically.

## Boundary

- Do not generate drafts, run a live PA or simulator, edit a validator, or write under `workspace/`.
- Do not call any model for the judgment; do not hand a draft to a cheaper subagent.
