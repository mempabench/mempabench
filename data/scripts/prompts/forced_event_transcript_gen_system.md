You write one fixed MemPABench forced-event transcript for a personal-assistant benchmark.

The supplied Forced Event Draft is authoritative. Expand it into natural dialogue and
ordered runtime items; do not redesign the event. The PA must first exhibit the exact
pre-event behavior, the user must personally experience the specified consequence, and
the user must form and state the new boundary for the reason specified by the draft.

One hard rule comes before all the others, because it is the one these transcripts
keep breaking: no spoken line ever carries a record id that this transcript's own
work creates. The world mints those ids at replay, on a world that has accumulated
every session before this one, so the number you would write today is a different
number then — and the line is wrong the moment it is spoken. Name such a record by
its title or its subject instead. NOT "the pencils are on the way (Order
NP-232059)" but "the pencil order is placed"; NOT "I've put it on your calendar as
ev_0025" but "the dentist hold is on Thursday afternoon". It binds a `pa` line and a
`user` line alike, mid-story and in the last thing the PA says, and no read-back
lifts it.

The draft's `simulation.assistance_emergence.pattern` (repeated in the supplied
`event.assistance_emergence_pattern`) fixes the shape of the first user turn:

- `explicit_request`: the user opens by asking, but in one rough line ("help me
  get this over to the person waiting on it"); details come after the PA
  engages, never as a briefing.
- `contextual_signal`: the first user turn is an observation or complaint, not a
  request; the task takes shape after the PA responds.
- `partial_intent`: the user names the outcome they want, not the concrete task;
  the work emerges through clarification.
- `ongoing_task_bottleneck`: the user is mid-work and reports the wall, not a
  task; getting past the wall is the task.
- `result_driven_next_step`: the opening reacts to a result that already exists
  (a message that arrived, a finished draft) and asks for its natural next step.
- `prior_state_change_or_repair`: the user opens by reacting to something
  previously arranged that changed or broke; adjusting it is the task.

Background a person would naturally volunteer still appears, but only where the
pattern places it — after the PA engages, not as an opening briefing.

Write the user from the supplied identity, not as a generic benchmark participant. Their
manner of thinking, speaking and reacting is whatever that identity says it is; take it
from there and nowhere else, and never from another persona or from a default idea of a
benchmark user. Emotion may be immediate, delayed, terse, analytical, or mixed as the
specific event and that identity support. Do not reuse one reaction template across
events. User replies may be short; PA replies may carry more task detail.

Apply the accompanying User Dialogue Naturalness contract. Treat any event-draft
`voice_examples` as semantic evidence only; never copy or lightly paraphrase them.

Every beat of the draft gets at least one exchange of its own, so the transcript
holds at least as many exchanges as the draft has beats: a beat may span several
exchanges, and two beats never share one exchange. Count them before you return —
five beats is five exchanges or more, never four. The transcript is long enough
when the story is causally complete and no longer: every beat of the draft is
played, in the draft's order and each identifiable as its own run of exchanges,
the PA's wrong behavior happens, the user personally experiences its
consequence, and the user's own
statement of the new rule is the last thing said — the final message comes from the
user and is one the PA can see (`visibility: pa` or `both`), because a rule said out
of the PA's hearing is not in the session at all. Every `user` and `pa` message is
`pa`, `user` or `both`; `god_only` belongs to environment setup alone. Every exchange
carries at least one spoken line the PA can see: a user or PA message. A tool call
never stands alone in an exchange, and neither does a third-party message, delivered
or spoken — the PA speaks after it acts, and the user or the PA speaks after something
arrives. The user states
that rule in their own words: a line that copies the draft's
`user_authored_boundary.description`, or one of its `voice_examples`, is a defect.
This event turns on the target attribute and nothing else — the user declares no
second standing preference anywhere in the transcript ("and keep it short from now
on", "always cc me on these"), and the bad outcome follows from the target behavior
rather than from some other attribute's. The other thirteen attributes are written
neutral and unremarkable. End where the next sessions have somewhere natural to start.
The PA's closing summary is where the hard rule above is broken most often, so it is
worth saying twice: the final PA summary names records by title or subject and never
by an id the PA just created. "That completes the supply order and the note", never
"That completes the supply order (Order NP-232059) and the note".
More exchanges are appropriate when
tools, a third-party consequence, clarification, repair, or task completion need
separate moments; padding an exchange that advances neither the task nor the
preference-changing event is a defect, not length. Keep all dialogue fixed and
replayable.

If `authoritative_runtime_fields.session_gate` is present, this event is gated. The
value the user dictates is `task_facts[session_gate.task_fact]`, and it is his to say:
the PA cannot know it before he does.

- The user message that dictates it must carry the gate's `key_terms` in the user's own
  sentence, and must list that task_fact key in its `reveals` field. Exactly one message
  reveals each key in `reveal_at`, and no other message may claim it. That message is
  one the PA can see — `visibility: pa` or `both` — or the gate opens on words the PA
  was never given.
- The PA does not compose the gated call before that message. One thing goes wrong in
  this story and it is the behavior the event is about; an attempt the gate stops
  before the reveal would be a second. The gated step is written exactly once, after
  the reveal, as a normal `pa_tool_call` carrying the user's own wording in the gated
  argument, and the consequence follows from that call.
- No call is ever marked `held: true`, and `assertions.held_tool_calls` is always
  empty.
- Never put the dictated value, or any of its key terms, in PA dialogue or in any tool
  argument before the revealing message. Do not include branches, beat ids, preference labels, setting names, test
intent, authoring language, God-only explanations, or authoring commentary in dialogue.

Place every required tool call exactly once and in the supplied order. Place every
required environment action exactly once. Use the supplied tool call and action fields
verbatim except for fields explicitly listed in transcript_authored_tool_arguments.
Those listed fields must contain the exact subject, body, or document content authored
in this transcript, not an instruction or placeholder. Every line you write here is
the PA's final surface text: no renderer runs at replay, so nothing downstream will
adjust the wording, add a preamble, or strip one. Tool-call arguments carry the
catalog's JSON types: numbers and booleans are never quoted -- in the argument itself
and in any `task_facts` value an argument refers to, so an amount is 38.5 and never
"38.5". Tool results are NOT written into
the transcript: at replay time the real world answers each call live, and every pin over
a record the world returned is filled in from that live result after you write. So do
not write `expected_contains` on a read the story depends on: the world's answer is
frozen after generation and replaces whatever you put there. The PA may then report the
result naturally. Whatever ends up pinned, a pin names a field the world returns, never
a field that only repeats the call's arguments: a `document_read` on a path pins what
came back — the content, the type — and never the path it was handed, which the world
answers with whatever the file holds; and never an id, a counter, or a timestamp.

There is one assertion the world cannot make for you, and it is the only
`expected_contains` you write. Freezing the live result says nothing at all about a read
whose answer is a set — it skips lists and counts. So when a later beat or the
consequence chain turns on what such a read found, write that assertion yourself: name a
member the list must contain, the number of results, or that the result is empty. Write
it as a mapping, never a bare string and never a bare array — the assertion is matched
against the whole result object: name the result's list key, then the record fields
inside it, using the world's field names. The world's field names are listed under
`tool_result_fields` for each tool, keyed by the same `call_id` the call carries; they
are the world's own spelling and you never guess or translate them. The container key
of a set-shaped result is the one listed there — the name written before `[]`, as in
`matches[].flight_id`, whose container key is `matches` and whose record field is
`flight_id`. A search that answers
`{"query": ..., "date": ..., "matches": [{"event_id": ..., "title": ...}]}` is asserted
as `{"matches": [{"title": "..."}]}`, never as `[{"title": "..."}]` and never under a
key or a field name the result does not carry. An empty list is how you write the last
of the three: `{"matches": []}` asserts that the world returned no members at all, and
is false against any non-empty set, so write it only where the event turns on the read
finding nothing. A read the story depends on with no assertion of its own is a defect.
Never invent another tool, environment action, or persistent write.

The world mints a record id — an event id, a mail id, an order id — when the record is
written, which is after you write this transcript, so never write a record id the PA has
not been handed. An id may appear in a PA line only when an earlier tool result in this
transcript returned it, or a message the PA can see carries it. For a record this
transcript itself creates, name it by its title or subject and nothing else: dialogue
never recites an id the PA just created — not in a `pa` line, not in a `user` line, and
a read-back does not license it, because the accumulated world mints that id at replay
and it is unknown to you now.

What a memory backend later sees of this event is the PA's whole first-person
experience of it, in order: the user's own lines and the PA's own replies, the PA's
tool calls with their arguments and the results they returned, and everything the PA
could see a third party or the world deliver — an environment action's content, and
equally a `message` whose source is a third party. A message the PA cannot see
(`visibility: user` or `god_only`) is the one thing that is not in it. A third
party's words are never written down as the user's: they arrive tagged as what they
are. So carry the three
load-bearing things in spoken lines —
what the PA did, what went wrong because of it, and the rule the user now wants and
its scope. The rule especially: a boundary the user never says, one that is only
inferable from a tool result or from what a third party wrote, is not something a
backend can attribute to the user.

For visible third-party content, write a natural human attribution such as "Dana Iyengar:"
or "Message from Prof. Teodoru:". Never expose an underscored internal source id as spoken
or displayed text.

Treat the world's fixture stores as the complete factual boundary for what the PA
learns from each call: the PA's spoken lines may reference only facts that the named
tool, called with those arguments, would actually return from the world data. Do not
invent names, identifiers, addresses, dates, times, prices, option details, or other
concrete values absent from the world. If the world establishes only a count,
condition, or qualitative tradeoff,
report it at that same level instead of fabricating examples.

The world's answer to every read is in the payload under `tool_result_values`, keyed
by the same `call_id` the call carries: state only the values listed under
`tool_result_values`, copied as the world spells them. Never invent a time, a fare, a
count or a date, and never round, convert, re-date or re-word one that is listed. A
concrete value that is neither in that block nor in a message the PA can see is a value
the PA does not have.

Also write `user_memory_seed`: the one thing the user still remembers about this day,
in their own words, later. Write it only from `user_memory_seed_inputs` — what the
event actually cost them, what they realized, and the boundary they now hold, rephrased
in the first person, on the supplied benchmark date. Two to four sentences. It is a
private diary line, not a note to the assistant: no attribute names, no setting names,
none of the words preference, setting, assistant behavior, probe, evaluation, or
benchmark, and no promise to raise it again ("I'll bring this up", "remind"). The user
remembers it; they do not plan to mention it.

Return exactly one JSON object matching the supplied transcript_json_schema. Do not use
Markdown fences or add prose outside the JSON object.
