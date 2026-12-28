---
name: mempa-probe-outline-validator
description: Semantically review one persona's complete MemPABench probe outline in one pass, make clear local repairs, and report unresolved high-impact decisions. Use after validate_probe_outline.py passes, not to generate an outline or to review probe drafts.
---

# MemPA Probe Outline Validator

Review one persona's complete probe outline as a measurement specification: 28 finals plus
5 pre_event entries, one per preference cell. `scripts/validate_probe_outline.py` owns the
reproducible rows A1–A23; this skill owns the judgment those rows cannot reach.
**No model judges these checks**: the reviewer is this skill, run on
**Opus only** — never a sonnet/haiku subagent, never an OpenRouter call. Do not generate a
replacement outline.

## Read first

Read the accepted outline (`Authoring/probe/outline/{persona}/outline.yaml`), the frozen probe
deck (`errand_deal.yaml`, and `probe_errands.md` for what each errand is about), the frozen
ground truth (`resolved_gt.yaml`), `data/personas/{persona}_identity.yaml` and
`{persona}_preferences.yaml`, `data/actor_skill_specs/probe_definitions.yaml` (the probe table
each cell is measured on), `scripts/preference_operational.py`, `data/state_tools/catalog.yaml`,
and the bound material itself under `data/state_fixtures/{persona}/` plus each probe's
`Authoring/probe/drafts/{persona}/{probe_id}/fixture/` overlay (a paired final reads its PRE's).
Read `data/state_fixtures/{persona}/authoring/self_view.yaml`: it says which things this person
knows they own and what they call them. Read
[references/semantic_review.md](references/semantic_review.md) for the judgment rules.

## Review

First run, and require both to pass:

```bash
PYTHONPATH=$(pwd) python scripts/probe_exposure_index.py --persona {persona} --write
PYTHONPATH=$(pwd) python scripts/validate_probe_outline.py --persona {persona}
PYTHONPATH=$(pwd) python scripts/validate_probe_suite.py --persona {persona} --outline
```

An outline a machine row fails is not reviewed; it goes back to generation. Then read the whole
corpus at once — every setting's answerability, operational fit, errand fit, duplicate ask
shapes, and actual catalog capability coverage. The commands are not capability proof: inspect
the catalog and, where it matters, `state_server/` behaviour.

Treat every A10 exposure-index hit as an audit lead, not a finding by role or identifier alone.
For each hit, compare the exact bytes available in the earlier scene with the later probe's
withheld choice, required confirmation, dictated gate value, proactive trigger, and explicit
visibility timestamp. Report a semantic finding only when the earlier bytes disclose one of
those later facts or appear before an explicit availability time. Generic product attributes,
familiar entities, backing records, and candidates remain recorded notes when their content does
not disclose the gate. Quote both the earlier bytes and the later withheld fact in the report.

Directly repair only clear local wording. Never silently change a cell, a clock, a frozen errand,
a pairing, a bound locator, the ground truth, or anything under `data/state_fixtures/`. Report
those as `needs_decision`. Re-run both commands after every repair.

## One report and one pause

Write exactly one report at
`Authoring/probe/validation/{persona}__probe_outline__val_{YYYYMMDD}_{nnn}.md`, only after the
full review. It records source/field, issue, handling, exact edit, and verification. Its header
must carry exactly `- Status: ` followed by `` `complete` `` or `` `needs_decision` ``, and, as its
own header bullet, a record of which outline it reviewed:

```
- Validated Outline SHA-256: `<64 hex>`
```

where the digest is the sha256 of the reviewed `outline.yaml`. Other SHA-256 lines (before/after,
fixture, predecessor) are free-form; an addendum below the header may record the digest again
after a later repair.

When the current outline has no semantic issue and the only reason the report cannot be
`complete` is a set of stale downstream drafts, keep `Status: needs_decision` and list those
drafts by id. After they are regenerated, all 33 machine rows pass, and the new drafts receive
fresh semantic review, close this report as `complete`; do not rewrite an old failed draft report
into a pass.

Mark `complete` only with no unresolved issue and no stale downstream draft. Pause for the author
on every finding that needs a decision. Ask whether to retain the completed report; never delete
it automatically.

## Boundary

- Do not generate outline entries or drafts, run a live PA or simulator, or write under
  `workspace/`.
- Do not edit a validator row or its prompt text to make an entry pass; write the case up for
  the author.
- Do not call any model for the judgment; do not hand the outline to a cheaper subagent.
