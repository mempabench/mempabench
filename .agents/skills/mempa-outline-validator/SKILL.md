---
name: mempa-outline-validator
description: Semantically review one complete deterministic MemPABench Outline, make clear local repairs, and report unresolved high-impact decisions. Use after validate_outline.py passes, not to generate a new Outline or validate session drafts.
---

# MemPA Outline Validator

Review a complete, opening-bound Outline as a benchmark specification. Do not call
OpenRouter or generate a replacement Outline.

## Read first

Read the accepted Outline, persona identity/matrix, persona Timeline, World Design,
`scripts/preference_operational.py`, `scripts/outline_schema.py`,
`scripts/validate_outline.py`, the Outline system prompt, opening assignment, the
toolbox coverage script, and the fixture digest
(`scripts.world_context.fixture_digest(persona)`) that shows what each bound document
actually says. Also inventory existing Normal drafts, Forced drafts, and
Forced transcripts so stale downstream work is visible. Read
[references/semantic_review.md](references/semantic_review.md) for judgment rules.
Before the Outline itself, review the persona's `self_view.yaml` with
[references/self_view_review.md](references/self_view_review.md) (run
`python scripts/validate_self_view.py --persona {persona}` first).

## Review

First run:

```bash
python scripts/validate_outline.py Authoring/outline/drafts/{persona}/outline.yaml
python scripts/report_toolbox_coverage.py Authoring/outline/drafts/{persona}/outline.yaml
```

Then read the full corpus: continuity, branch viability, operational fit, evolving
causality, opening fit, duplicate story shells, and actual catalog capability
coverage. The coverage command is not capability proof; inspect catalog and, when
needed, StateServer behavior.

Directly repair only clear local wording, expected-domain, gap, continuity, or
opening-expression errors. Re-run both commands after every repair. Never silently
change Timeline identity/clock, target cells, fixed opening mapping, evolving
causality, toolbox implementation, or downstream drafts/transcripts. Report those
as `needs_decision`.

Write one final report at `Authoring/outline/validation/{persona}__full_outline__val_{id}.md` only
after the full review. It records source/field, issue, handling, exact edit, and
verification. Its header must include exactly `- Status: ` followed by `complete`
or `needs_decision`, and `- Validated Outline SHA-256: `<digest>``, which records
the final reviewed Authoring Outline. Mark it `complete` only with no unresolved
issue and no stale downstream artifact; otherwise mark it `needs_decision`. Ask
whether to retain the completed report; never delete it automatically.

Other SHA-256 lines (before/after, fixture, predecessor) are free-form; the
reviewed-Outline record is its own header bullet:

```
- Validated Outline SHA-256: `<64 hex>`
```
