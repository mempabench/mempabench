# Building a new user

These are the scripts and agent skills that built the four released users. You need them only to add a user or change one. To run the benchmark, see [running.md](running.md).

The scripts generate and check. The skills in [`.agents/skills/`](../.agents/skills) write or review with a coding agent. Steps marked **You** wait for a person. Generation calls OpenRouter and costs money; commands with `--max-usd` stop at a budget. Run each script with `--help` for its options.

## 1. Preferences and identity

Input: parsed transcripts of the source person, one JSON record per scene, in `data/transcripts/parsed/`. We do not release transcripts or the scripts that collected them.

| Step | Run |
|---|---|
| Find evidence and propose a setting per preference and context | `python -m data.extractor.extract` |
| **You** decide the uncertain cells | `python -m data.extractor.generate_hitl`, edit the file, then `python -m data.extractor.apply_decisions` |
| Collect identity facts | `extract --identity`, then `python -m data.extractor.synthesize_identity` |
| **You** decide the identity facts | `python -m data.extractor.generate_identity_hitl`, edit, then `python -m data.extractor.apply_identity_decisions` |

## 2. Anonymization

| Step | Run |
|---|---|
| Propose replacement names | `python -m data.anonymizer.anonymize` |
| **You** read and edit the proposed names | run it again with `--approve` |
| Check that no known marker remains | `python -m scripts.check_anonymization` |
| Check that the person still reacts the same way | `python -m scripts.probe_archetype` |
| Final review | skill `mempa-anonymization-validator` |

## 3. World

| Step | Run |
|---|---|
| Schedule of sessions | skill `mempa-timeline-writer` |
| World Design | skill `mempa-world-design-writer`, then `python -m scripts.check_world_design` |
| Files and records in the tools | skill `mempa-l0-world-writer`, then `python -m scripts.validate_l0_world` |
| What the user knows about their own world | `python -m scripts.extract_self_view`, then `python -m scripts.validate_self_view` |

## 4. Accumulation sessions and preference changes

| Step | Run |
|---|---|
| Assign errands and openings | `python -m scripts.freeze_errand_deal`, `python -m scripts.freeze_opening_assignment`, `python -m scripts.freeze_forced_opening_assignment` |
| Outline | `python -m scripts.generate_outline`, then `python -m scripts.validate_outline` and skill `mempa-outline-validator` |
| Add the records the outline asks for | `python -m scripts.apply_fixture_additions` |
| Sessions and preference-change events | `python -m scripts.generate_event_corpus`, then `python -m scripts.validate_event_corpus` |
| Fixed transcript of each change event | `python -m scripts.generate_forced_event_transcript` |
| Review | skills `mempa-normal-event-validator`, `mempa-forced-event-validator`, `mempa-forced-event-transcript-validator` |

## 5. Probes

| Step | Run |
|---|---|
| Assign probe errands | `python -m scripts.freeze_errand_deal --probe` |
| Outline | `python -m scripts.generate_probe_outline`, then `python -m scripts.validate_probe_outline` and skill `mempa-probe-outline-validator` |
| Target settings | `python -m scripts.resolve_probe_ground_truth` |
| Probe sessions | `python -m scripts.generate_probe_session`, then `python -m scripts.validate_probe_session` and skill `mempa-probe-draft-validator` |
| Coverage | `python -m scripts.validate_probe_suite --drafts` |

If a session needs a tool that does not exist, use the skills `mempa-tool-fixture-builder` and `mempa-tool-fixture-validator`.

The review skills fix clear local problems and stop for **you** when a finding needs a decision.

## Data and tests

The public data has the finished users. It does not have the World Design and Timeline documents or the errand deals, which steps 4 and 5 read. For a new user, step 3 and the first row of steps 4 and 5 create them. The tests that read these documents for the released users are listed in [`tests/design_doc_tests.txt`](../tests/design_doc_tests.txt) and are skipped when the documents are absent.
