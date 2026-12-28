---
name: mempa-tool-fixture-builder
description: Investigate named Outline capability gaps or complete-corpus environment gaps, design the smallest change, and implement only an approved design. Do not invent story requirements.
---

# MemPA Tool Fixture Builder

One workflow has a Design phase and an Implementation phase. Named Outline gaps
and a post-corpus review are different input scopes, not modes.

## Design phase

Read only the named `task.toolbox_gap` entries at Outline stage, or the complete
passed corpus after the corpus gate. Compare the requested capability to catalog,
fixtures, and StateServer. Distinguish reusable capability, missing capability,
fixture/argument problem, and a new business domain. Write the smallest proposed
change under `Authoring/tool_fixture/designs/{build_id}/`, then stop for explicit
user approval. Do not mutate catalog, fixtures, StateServer, or Outline here.
The shared-world rules those four categories rest on are in [references/reuse_rules.md](references/reuse_rules.md), read by `mempa-l0-world-writer` too.

## Implementation phase

Implement only the approved design. Run focused schema/catalog tests, a scratch
StateServer call, and result-field checks. A normal existing-domain gap may remove
only the exact resolved `task.toolbox_gap`; it may not alter stories, identity,
opening, expected domains, contracts, or downstream drafts. Then rerun toolbox
coverage and `validate_outline.py`.

If the change touched `data/state_fixtures/{persona}/authoring/world_canon_L0.md`
or any fixture document, re-extract `authoring/self_view.yaml` in the same commit
for each object whose content changed (`scripts/extract_self_view.py --persona
{persona} --only <object>`) and run `scripts/validate_self_view.py --persona
{persona}` to zero errors before requesting review. The file's
`extracted_from.canon_sha256` / `fixture_digest_sha256` only record what it was
extracted from; nothing checks them. What is checked is content: a self_view
entry the fixtures no longer bear out fails `validate_self_view.py` and is
refused when loaded (`self_view_stale`).

After a corpus-scope environment change, list affected Normal and Forced drafts,
run their validators, then run `validate_event_corpus.py` before requesting the
separate Tool Fixture Validator review. If impact cannot be narrowed, revalidate
the full corpus. Any failed gate leaves the gap or environment work unresolved.

New domain need is high impact: stop and obtain separate approval covering schema,
prompt, catalog, domain-sync test, and affected Outline expected domains.
