---
name: mempa-tool-fixture-validator
description: Independently review the global MemPABench tool, fixture, catalog, and StateServer state after a complete corpus has passed its current gate. Do not approve Builder designs or mutate implementation.
---

# MemPA Tool Fixture Validator

Use only after individual draft validators and `validate_event_corpus.py` have
passed after the latest environment change. Independently check catalog naming,
parameterization, fixture consistency, handler arguments/results, writes and
readback through the real StateServer. Report findings under
`Authoring/tool_fixture/validation/`; do not silently repair or approve a
Builder Design. If a new environment change is needed, return it to the Builder
Design phase, followed by the affected-validator and corpus-gate regression chain.
