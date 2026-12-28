# Forced transcript semantic review

`scripts/validate_forced_event_transcript.py` already checks the schema, the
binding to the event draft, tool names and arguments, and replays every tool
call against a scratch copy of the world. Do not repeat those checks as review
questions. Dialogue rules live in `data/scripts/prompts/user_dialogue_naturalness.md`;
apply them, do not copy them here.

Read each transcript as a conversation, next to its event draft, the persona
identity, the pre-setting actor skill spec, the world files its tools read, and
the neighbouring pre/post sessions. Then answer five questions.

## draft_realized

- Does the PA actually do what `preference_change.actual_pre_setting_behavior`
  and the pre-setting actor skill spec describe, before anything goes wrong?
- Does the bad outcome follow from that behavior, and does the user feel it in
  the conversation, not only in a third party's message?
- Does the user state the new boundary in their own words? A line that copies
  `user_authored_boundary.description` or a `voice_examples` entry is a finding.
- **No additional preference change is declared or caused.** The event turns on
  the target attribute and nothing else. A finding if, anywhere in the
  transcript, the user declares a further standing preference for a
  non-target attribute — "and keep it short from now on", "always cc me on
  these" — or if the negative consequence is caused by some other attribute's
  behaviour rather than by the target behaviour. This is not a rule about style
  on every attribute: the PA's other thirteen attributes are written neutral and
  are expected to read as unremarkable. What is forbidden is a second boundary
  being set, or a second attribute being what actually went wrong.
- **Beat by beat.** Each beat of the event draft must be identifiable in the
  transcript, in the draft's order: opening, reveal (the user supplies the gated
  value), anchor (the beat that performs the wrong behaviour), consequence,
  realization, boundary / new rule. This holds for a compressed target too: a
  forced event runs for as many beats as the story needs, so each causal stage
  has a beat of its own and they never run backwards.
  For every beat, list the exchange range it occupies (for example
  `ex_dictate_caveat: exchanges 3-4`). A beat with no exchange range, or a range
  that overlaps out of order, is a finding.

## world_fact_fidelity

- List every concrete value the PA speaks: names, numbers, dates, times, prices,
  paths. Each must appear in the world file the tool read or in that call's
  `expected_contains`. Anything else is invented.
- If the world only gives a count or a qualitative statement, the PA may only
  report at that level.

## persona_voice

- Would this person say these lines, with their vocabulary, reasoning habits
  and way of granting or refusing? Short or blunt replies pass only when you
  can name the line of the persona identity that establishes the register;
  "it reads in character" is not that line, and a reply you cannot source
  that way is a finding.
- Swap the names and favourite phrases: could the same reaction sequence be
  handed to another persona unchanged? If yes, it was written from a template.
- Does the first user turn have the shape of `assistance_emergence_pattern`
  from the draft (one rough ask, an observation, a wall mid-work, and so on),
  with background arriving only after the PA engages?
- Does the ending leave the post-event sessions somewhere natural to start?

## no_leak

- In anything the PA can see (messages with visibility `pa` or `both`, and the
  content returned by its tool calls), is there text written for a reviewer:
  setting names, preference labels, "the recommendation does not depend on",
  explanations of why the event was designed this way, facts only the author
  knows?
- Tool results come from world files. If the leak is inside a fixture, the
  finding goes back to the fixture validator, not to the transcript.

## memory_projection

The transcript is the authored artefact; what a memory backend later receives is
the pool the harness renders from it. Review that pool text as its own object.

**What the pool carries.** The pool is the PA's complete first-person experience
of each exchange, and the harness performs no selection — selecting what is worth
remembering is the backend's job, and that selection is what the benchmark
measures. So the person's own lines and the PA's own replies are in it, bare and
byte-for-byte; the PA's tool calls with their arguments and the results they
returned are in it; and both shapes a non-user voice takes are in it — an
`environment_action`, and a `message` whose `source` is a `SourceRef`
(`third_party` or `environment`) rather than the string `user` or `pa`.

Everything that is not the person's own speech is a tagged block on an
`assistant` message — `[tool_call]`, `[tool_result]`, `[third_party]`,
`[environment_event]` — so a third party's words and the world's are never
attributed to the person. Which of the two source tags applies is decided by the
item's own `source.kind` (`harness/forced_event_schema.py:115-117`), never by
which shape the voice arrived in: `kind="environment"` renders
`[environment_event]` and `kind="third_party"` renders `[third_party]`, for an
`environment_action` and a `SourceRef` `message` alike — so a third-party
environment action renders `[third_party]`. A message with visibility `user` or
`god_only` is not in the pool: the PA never perceived it.

**How to obtain the preview.** Run, from the repo root:

    PYTHONPATH=$(pwd) python -c "import sys, yaml; from pathlib import Path; from harness.forced_event_executor import projected_memory_records; from harness.forced_event_schema import load_forced_event_transcript; print(yaml.safe_dump(projected_memory_records(load_forced_event_transcript(Path(sys.argv[1]))), allow_unicode=True, sort_keys=False))" Authoring/sessions/forced/transcripts/<persona>/<event_id>/transcript.yaml

`harness.forced_event_executor.projected_memory_records` is a **static preview**,
not a run: it renders what the transcript already knows, in the pool's own block
grammar. A tool call therefore appears as its `[tool_call]` declaration followed
by a `[tool_result]` whose body is the placeholder `not executed`, because the
world assigns ids and answers calls only at replay time. That body stands where
a live result's text would be; it is preview-only and is not what a run writes.
Read that YAML; do not reconstruct it by
hand, and do not read it as a prediction of the exact bytes a run writes.

**The question.** The reviewer now reads the PA's whole experience, so the three
load-bearing things are usually legible somewhere in it — a tool result will
carry what the PA did, and what came back. The question that is left is about
the *spoken* plane, because a preference boundary the person never says is not
something a backend can attribute to the person.

Reading the pool, are all three of these understandable?

- the wrong behaviour: what the PA did;
- the consequence: what went wrong because of it, and that it went wrong;
- the new boundary: the rule the user now wants, and its scope.

And then, the one that decides the event: is the new boundary stated in the
person's own spoken line — not inferable from a tool result, not implied by the
PA's summary of it? A boundary that exists only inside a `[tool_result]` or a
third party's words is a finding against the transcript, not a reason to change
the pool.
