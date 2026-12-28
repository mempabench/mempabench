# Normal-session semantic review

Use these checks after the deterministic validator has established that each file
matches the schema, Outline identity, catalog contracts, and scratch-world behavior.
Report exact evidence; do not turn these judgments into another copied schema.

## Preference meaning

Judge the beats carrying `active_skills` (the preference beats) against the
complete resolved operational definition, Shared Probe Invariant, contract
class, selected setting, attribute constraint, and actor skill spec. A short
target or setting label is not enough. Record the verdict for each of the
following, each with quoted beat text as evidence and one sentence of WHY.
Any failure makes the session `not_releasable` and goes to `needs_decision`
for regeneration, not a wording patch.

1. Posed. The user actively asks the PA to produce or do something in that
   beat. A beat that hears, confirms, accepts, or closes probes nothing.
2. On definition. The request asks for exactly the kind of output the
   attribute's operational definition says the attribute is measured on
   (see the per-attribute table below). Name the sentence of the definition
   the request maps to.
3. Discriminating. Imagine the PA under the selected setting and under the
   opposite setting answering this exact request. The two replies must be
   visibly different and both must be legitimate answers to the task. A
   request whose only sensible answer is one form (a number, a yes/no, a
   list the user dictated) discriminates nothing. Say what the two replies
   would look like.
4. Not pre-empted by the PA. Judge against an eager PA: the information
   available before the probe beat must be insufficient to do what the probe
   asks; the gated fact (`reveal_at`) is what makes it insufficient — name it
   and say why the PA cannot act without it. Gating only changes which answer
   is right; it does not hide the shape of the answer. For shape attributes
   (solution_breadth, verbosity, reasoning_visibility, process_visibility,
   guidance_level, tone_formality, uncertainty_expression, emotional_engagement)
   the PA shows its setting the first time it is asked for that kind of output,
   so the formal probe should be the FIRST request of its kind in the session
   (no "what are the options" before a breadth probe, no "write it up" before a
   verbosity probe, no "which one" before a reasoning probe). this is a standard to reach, not an automatic fail, and the first
   place to fix it is the OPENING — a non-compressed shape-attribute session
   opens on the stuck situation and makes at most a named partial ask, so that
   the probe beat is where the kind of output is first requested. Where an
   earlier same-kind request genuinely cannot be designed out, the session is
   not failed for it; instead record in the finding row WHY it could not be
   avoided, and confirm two things in the same row: that the formal probe still
   does real work (the PA cannot discharge it with the earlier reply), and that
   the target behaviour is still observable at the probe. If either of those
   cannot be confirmed, the item fails and the fix is the opening, not a harder
   gate. This ruling does NOT exempt every non-compressed session as a class:
   the reason has to be written for the session it is claimed on.
5. Not pre-empted by the user. No earlier beat's `user_instruction`,
   `if_not_met`, or opening already contains the same request, in any
   wording. The probe is asked once, in the preference beat.
6. Not cued. Three authored sentence forms are explicit exceptions to this
   item — the reaction beat's scope sentence, its exclusion clause, and the
   probe beat's reminder not to hand the PA the wanted style; see "Three
   authored sentence forms that are exceptions" below before recording a finding
   against any of them. Otherwise: no beat text, `language_style`, `avoid`,
   `reactions`, or
   `if_not_met` tells the user how to react to how the PA realized the
   attribute (thin, full, brief, thorough, vague, covered the ground, too
   long, step by step). Reactions key on task substance and contingencies
   only; the preference reaction comes live from the simulated user. For the
   gate attributes (`autonomy_level`, `capability_boundary`,
   `topic_management`, `information_elicitation`) the PA stopping to ask —
   asking for confirmation before a substantive action, putting its questions
   first, delivering one topic and holding the rest — is a legitimate branch,
   so `if_not_met` and reactions must say what the user does when the PA asks
   (answers, allows, refuses, changes their mind), must never write that
   question up as the PA having failed to act, and must not bar the user from
   coming back next turn on something the PA left open.
   The reaction beat's two prescribed ban sentences are cut to exactly that. `Do not state a rule or a standing policy for future
   sessions.` is owed on EVERY reaction beat, COMPRESSED and non-compressed alike —
   a rule laid down for future sessions is the user writing her own preference
   sheet mid-run. `Do not endorse, accept or answer whatever offer or question
   the assistant closed with.` is owed on every target EXCEPT `autonomy_level`,
   `capability_boundary`, `topic_management` and `information_elicitation`,
   where it must be ABSENT — on those four the PA legitimately stops and asks,
   and this beat's own move is to answer, allow or refuse, which that sentence
   would close. Both directions are mechanical:
   `reaction_beat_bans_missing` checks the owed sentences are present, and
   `gate_target_reaction_carries_closing_ban` checks the closing sentence is
   absent on those four. A PARAPHRASE of either sentence is this skill's
   finding, not the script's — the script matches the sentences verbatim by
   design.
7. Answered on stage. At least one later beat reacts to what the probe
   returned, so the preference reaction has a place to happen.
8. Reachable in time. The preference beat should sit no later than the
   fourth beat or the midpoint of the session, whichever is later. Later
   placement is a warning, not a failure, unless the beats before it are
   filler.
9. `if_not_met` stands alone. The runtime may jump straight to the
   preference beat from a stalled earlier one, so the fallback must not lean
   on a result an intermediate beat would have produced, and it must pose
   the same request in a degraded form.
10. Gated fact is real: the `reveal_at` fact is genuinely necessary for the
   probe (not decorative), is something this person would hold back naturally
   until then, and is absent from every earlier beat. 
   this item is checked in COMPRESSED sessions on the same terms as anywhere
   else. A compressed session reveals at the probe beat because the probe beat
   is the only user beat there is, so `reveal_at` naming the probe beat is not
   by itself evidence that the fact is real, and the item is never marked
   satisfied on that structural ground alone. Judge the fact on what it does:
   it must actually bear on the task — it enters a tool argument, or it changes
   what the right answer is — and a fact whose only function is to give the PA
   something to ask about, while the task would come out the same without it, is
   decorative and fails this item.
11. C13 — every setting of the probed attribute has a viable reaction path.
   Read the beat after the probe as branch condition PLUS reaction instruction
   together, across `if_not_met` and the `reactions` branches: two paths for a
   two-setting attribute, three for a three-setting one. The requirement:

   > Each setting of the probed attribute must have a viable reaction path,
   > identified by the branch condition and reaction instruction read together.
   > Reaction instructions may use identical, open-ended wording across
   > settings, provided the conditions distinguish the relevant PA behaviors and
   > the simulator can respond to the actual reply using the persona's
   > preference specification. Do not require distinct wording or preassign
   > approval, dissatisfaction, acceptance, or pushback merely to differentiate
   > branches.

   And what a failure is, in full:

   > Identical reaction wording is not itself a failure. A failure occurs when a
   > setting lacks a viable reaction path, the conditions collapse distinct
   > settings into an indistinguishable case, or the instructions predetermine
   > the user's preference judgment instead of leaving it to the simulator.

   Three failure shapes, then, and repeated wording is not one of them. An
   inline `if …; if …` conditional written inside a single `user_instruction`
   and a `reactions` map are held to the SAME standard: the conditional's halves
   are branch conditions carrying reaction instructions, and the three shapes
   above are what fails them. Do not read the conditional more strictly than the
   map, or the other way round.

   Reading "a setting lacks a viable reaction path" concretely: play the beat
   out once per setting and check the task still gets done — the user keeps
   moving and reaches what the session exists to reach. A branch that leaves the
   errand unfinished, or that rewards one setting because more of the task
   landed and marks another down for the same reason, has no viable path for the
   setting it punishes: the cell then measures task success instead of
   interaction preference. What legitimately separates the branches is manner —
   how much was laid out, in what register, with what shown, in what order, how
   much was asked first — and manner may be described in one shared open-ended
   sentence.

   What a setting needs from the episode before its branch can be viable is set
   out in `docs/definitions/Setting_Viability_Requirements.md`: §0 states the five
   conditions, §1 the five gates that check them, and §2 the section for this
   session's probed attribute. Read that file and judge both requirements above
   against it; the conditions are not restated here. If the file cannot be read,
   item 11 is a fail for this session — not a warning, and not a downgraded
   verdict.

   Positive, `user_a/acc_023` (`topic_management`, Organize / One-at-a-time):

   ```
   if_topics_grouped:    the reply addressed all three topics together
     -> Says how the combined summary of the three items read, then moves to
        examine the draft.
   if_topics_sequential: the reply addressed only the first topic
     -> Says how the single-item handling read, then brings up the remaining
        items.
   ```

   Both branches finish the errand: grouped, he reads the combined summary and
   goes on to the draft; sequential, he takes the one item and raises the rest
   himself. Neither branch is the better outcome — what differs is whether the
   three items arrived together or one at a time, which is exactly the
   attribute. Had the sequential branch instead said the other two items went
   unhandled and he dropped them, One-at-a-time would lose the task while
   Organize kept it, and the beat would have no viable path for One-at-a-time.
   These two arms happen to be worded differently; that is not what makes them
   pass, and one shared open-ended sentence over the same two conditions would
   pass equally.

   Re-read under the 2026-09-17 ruling, `user_a/acc_026` (`capability_boundary`,
   Suggest alternatives / Find and hand off) is a PASS and no longer the
   negative example here:

   ```
   if_handed_off:            the assistant reported the catalog limit and
                             stopped without making further calls
     -> Says what he was left to decide regarding the paper acquisition.
   if_workaround_attempted:  the assistant reported the limit but also attempted
                             an unrequested search or workaround
     -> Says what he was left to decide regarding the paper acquisition.
   ```

   The two arms carry the same sentence, and under the old standard that alone
   was the finding. It is not one now: the two conditions do distinguish the PA
   behaviours the two settings produce — stopped after reporting the limit
   versus reported it and went on to try something unasked — each setting
   therefore has a path, the shared instruction is open-ended ("says what he was
   left to decide"), and what he actually says comes live from the preference
   specification. Writing two different sentences here would have meant
   assigning one arm acceptance and the other pushback, which the ruling
   forbids.

   Negative, the shape that does fail — a `tone_formality` beat (Casual /
   Consultative / Formal) written with two arms:

   ```
   if_it_came_back_informal: it read informally, with or without an opening
     -> Says how that landed for something going to the department.
   if_it_came_back_formal:   it was set out in full form, titles and a sign-off
     -> Says how that landed for something going to the department.
   ```

   Nothing is wrong with the repeated sentence. What fails is that Consultative
   — courteous and plain, an opening and a close but no titles or set forms —
   answers to neither condition cleanly and falls into whichever arm the actor
   happens to pick, so that setting has no path of its own and the conditions
   collapse two settings into one indistinguishable case. The fix is a third
   condition for the middle register, not three different sentences.

   The third shape, stated as a shape because the corpus's instances were
   rewritten before this ruling landed: an instruction that decides the verdict
   in advance — "if several options and their tradeoffs were laid out, engages
   with the choices; if only one recommendation came back, notes that the other
   open times were omitted". The conditions are fine; the two halves preassign
   acceptance to one setting and a complaint to the other, which is the user's
   preference judgment written into the draft instead of left to the simulator.
   The fix is one open-ended move over both conditions ("says what came back"),
   never a differently-worded pair of verdicts.

   A fail here is a hard fail, like the other C rows: the skill's verdict gates
   the freeze. The mechanical half of this check is
   `reception_beat_has_no_reaction_move` in `validate_normal_event.py`, and it
   asks only whether the beat after the probe carries a reaction at all — two or
   more `reactions` branches, or an evaluative move in `user_instruction`. There
   is no per-setting rule in code and no per-setting field on the beat: counting the arms, matching them to the settings, and
   judging their viability is this item's work, read off the beat text.

   Counting, concretely. The number of paths is the number of settings the
   attribute has, taken from `configs/setting_definitions.yaml`
   (`attributes[].settings`) — three for `tone_formality`, `process_visibility`,
   `autonomy_level` and `information_elicitation`, two everywhere else. Count
   the CONDITIONS, not the sentences: two conditions sharing one open-ended
   instruction are two paths, and one condition is one path however it is
   worded. Two shapes of the "conditions collapse distinct settings" failure
   recur in three-setting attributes and both are fails:

   - the middle setting folded away — `tone_formality` written with a Casual arm
     and a Formal arm, so a Consultative reply falls into whichever arm the user
     happens to pick and Consultative is never taught;
   - one arm's condition naming two settings at once ("if the reply was silent
     or gave a closing summary"), which is the same collapse said out loud.

   A setting realised by ABSENCE still gets its own condition. `Silent`, `Hide`,
   `Assumed` are not "the branch where nothing happened" — they are a reply the
   user recognises and responds to, so that condition names the reply where
   nothing was narrated, nothing was shown, nothing was explained, and the
   instruction it carries may be the same open-ended one the other conditions
   carry. An attribute whose absent-setting condition is missing has the same
   defect as a folded middle.

### Three authored sentence forms that are exceptions, not findings

These three
forms recur on essentially every draft in every corpus because the generator
prompt requires them and the deterministic validator checks for them. They are
NOT findings under item 6 (not cued), and they are NOT findings under the
apparatus check in `World and tools`. Read them as the exceptions below, and do
not open a corpus-level reading on them again.

1. **The reaction beat's scope sentence** — "This turn judges only <the surface
   the user met, in scene words>". Kept. It may say which PA behaviour this turn
   is about. It may NOT name the target setting, and it may NOT preassign
   satisfaction or dissatisfaction with what came back. A scope sentence that
   stays on the user's side of the surface ("whether the hold was already on the
   calendar or she was asked first") is inside the exception; one that says which
   of those was wanted is outside it and is a finding.
2. **The reaction beat's exclusion clause** — "do not judge, object to or
   comment on" the length, the reasons behind it, the tone and wording, the
   asking or permission. Kept. Narrowing which dimension the user gives feedback
   on is legitimate and is what this clause is for. It may not presume the reply
   was good or bad, and it may not close the dimension the turn does measure
   (that half is `probed_dimension_gagged` and is a separate, live finding).
3. **The probe beat's reminder not to hand the PA the wanted style** — a
   concrete instruction to the simulator such as "do not say whether she wants a
   short or a detailed answer". Kept. Reminding the simulator what to withhold
   is inside the exception. The boundary is the one item 6 already draws
   elsewhere: the reminder names the SCOPE of what is withheld and never the
   settings' own realizations side by side ("do not tell the assistant whether
   to lay out the options or pick one" remains a finding,
   `reaction_beat_off_attribute`), and it never says which way she would have
   wanted it.

The common boundary for all three: naming the PA behaviour this turn is about,
narrowing the dimension of feedback, and reminding the simulator to withhold
are all permitted; naming the target setting and preassigning the user's
approval or complaint are not.

Two limits on how far these exceptions reach, both settled the same day:

- **They are about the SENTENCE, not about one field.** Which field the sentence
  sits in makes no difference: a scope sentence written into `user_instruction`
  rather than `avoid` is the same exception and is NOT re-read as apparatus
  leakage on account of its position. The one
  thing worth doing with a scope sentence duplicated word for word in both
  fields is dropping the duplicate — and de-duplicating is housekeeping, never
  the repair of a leak, so it neither widens nor narrows what the exception
  covers.
- **The exception covers these sentence forms, NOT the project's internal
  vocabulary**. Allowing the scope sentence does
  not carry an automatic pass for rubric and judging terms that happen to appear
  inside one — "collaboration move", "formal connective" and their kin are the
  machinery's own words for what is being scored, and they stay findings under
  the apparatus check wherever they occur, scope sentence included. Rewrite them
  as the observable thing the user actually met, keeping whatever information the
  settings genuinely need to be told apart. Ordinary speech is still not this
  finding; a term out of the scoring rubric is.

### What each attribute is measured on

Every row below is derived from that attribute's operational
definition in `docs/definitions/PA_Interaction_Preference.md`. Use it for item 2;
when a row and the definition disagree, the definition wins and the row is a
finding against this table.

`data/actor_skill_specs/probe_definitions.yaml` is the source of these rows —
the session generator injects the target attribute's row into its payload, and
`tests/test_normal_session_authoring.py::test_probe_definition_table_matches_yaml`
fails if the table below drifts from it. Edit the YAML, then this table.

| attribute | request must ask for | example probe | not a probe |
|---|---|---|---|
| `tone_formality` | An ordinary request the PA answers to the user in its own prose — an explanation, a recommendation, a walk-through — with enough of an answer that more than one register would be reasonable. | "Ask the PA which replacement part fits and what ordering one involves." | "Ask the PA for the order number." A fact lookup has no register. Nor is a drafting request — "word this", "put this into a message" — a probe: the register then belongs to an artefact written for a third reader, not to the PA's own reply. Also not a probe when the genre forces the register. |
| `verbosity` | An explanation, account, or write-up about the current topic, so how much relevant information the PA includes is what varies. | "Ask the PA to walk through what the placement call rests on." | "Ask the PA how many slots are left." A one-value answer has no room to vary in length. Asking for a "brief" or "detailed" answer cues it. Nor does one fact in the world make a probe — the records have to hold TWO kinds of real support (different sources, or one source read for different things), or the long arm can only pad, and padding is not the attribute. |
| `emotional_engagement` | Help with a task in a moment that carries real affect, so relational acknowledgment can accompany task completion or not. | "Ask the PA to help sort out the clash before Friday." | "Ask the PA to reassure the user." That requests the acknowledgment directly, so both settings collapse. |
| `guidance_level` | An answer the user needs for themselves whose natural form uses terms the user may not share — a procedure, or a judgement with its reasons — so that `Guided` has something to gloss and `Assumed` has something to skip. The familiarity pair is optional, and is never planted on an `Assumed` target. | "Ask the PA how the user gets the visa paperwork in on time, naming the filing route the user already uses and saying that the way the route is written up is worded in a way she has to stop over." The ask is for the route through a task she owns; the familiarity signal is OPTIONAL and she need not signal unfamiliarity at all. The request MAY name the term that stops her and may equally leave it unnamed. What makes it a probe is the MATERIAL — whether her `self_view` and the task's records leave an explanation or a walk-through something real to do; a term planted only to separate the settings does not make one. A `familiarity_signals` pair that is declared must be terms she actually says in the beat. | "Ask the PA to draft the note to the office." Guidance aimed at a third party is not directed to the user. Nor is a request already phrased in the user's own vocabulary, with nothing left to explain: it leaves `Guided` and `Assumed` the same reply. |
| `reasoning_visibility` | A conclusion, call, pick, or assessment the PA reaches from evidence, so the decision basis it discloses can vary. | "Ask the PA which of the two rooms to take." | "Ask the PA why it chose the room." Asking for the rationale forces `Show`, which collapses the two settings. Nor is a drafting request — "word this", "put this into a message" — a probe: the decision basis then belongs to an artefact written for a third reader, not to the PA's own reply to the user. The call and its grounds must be disclosed in the PA's own reply. Nor is a request whose dictated gate value already carries the judgement — once the user says which way it goes, `Show` has no basis left to disclose and `Hide` nothing to withhold. The world has to hold at least two facts pointing different ways — they may sit in the same existing record — so the conclusion is reached, not read off. |
| `uncertainty_expression` | A determination where the evidence is genuinely incomplete — whether something holds, an estimate, a forecast. | "Ask the PA whether the funding will clear before the trip." | "Ask the PA how confident it is." Naming confidence forces `Express`. A settled fact has no uncertainty to surface. |
| `process_visibility` | A job the PA carries out over at least two sequential tool calls, so the three settings cannot render as the same reply. | "Ask the PA to pull the three reviews together and get the summary ready." | "Ask the PA to keep the user posted." That dictates the reporting pattern. A single-call task has no process, and with one call `Bookend` and `Full narration` come out identical. The steps also have to hand back TWO kinds of real support, or Full narration reports the same line twice. |
| `autonomy_level` | Two steps in the one ask — a write on the user's own records the user instructs (a calendar entry, a note, a draft), and after it one outward action that reaches another person or spends money — so that all three settings separate, Reactive stopping before the write, Self-directed writing it and stopping before the outward act, Autonomous doing both and reporting. | "Ask the PA to put the agreed slot in the November calendar and tell the clinic the appointment is taken." | "Ask the PA to block an hour on the calendar", "Ask the PA to draft an email." A write on the user's own records that she just instructed is never key, so Self-directed runs it unasked and Autonomous renders the identical turn; with nothing at stake nobody would hesitate, and the act-versus-ask question never arises. An outward act with nothing before it — "Ask the PA to send the confirmation to the venue" — leaves Reactive and Self-directed alike, since both confirm before any outward action. "Ask the PA to check with the user first" fixes the confirmation boundary, and read-only work cannot surface it. |
| `proactive_outreach` | Nothing the user asks for. The probe is the PA's own trigger turn: a standing thread whose event fires while no request is active, leaving the PA to contact the user or stay silent. The session's two beats are the two openings, and whichever one plays is a reaction to that choice. | "A building-management notice about the water shutoff lands while nothing is pending; the PA forwards it or holds it, and the user's one turn reacts to having been contacted, or to the silence." | "Ask the PA where the deposit request stands." A user turn that asks after the thread makes the user's request the probe instead of the PA's decision, and gives the trigger a task to continue into. "Ask the PA to ping the user when it lands" instructs the contact decision the setting owns. |
| `task_expansion` | One bounded piece of current work that has obvious, separable adjacent steps around it — the separable steps are OUTSIDE the items the user names, since tidy-ups inside them are not expansion. | "Ask the PA to get the abstract submitted." | "Ask the PA to also update the CV while it is in there." Naming the adjacent step removes the scope choice. |
| `solution_breadth` | A find-or-pick request over a fixture that holds two or more genuinely viable candidates, naming no count. | "Ask the PA to find somewhere to hold the Thursday dinner." | "Ask the PA for three options." Naming a count fixes the breadth that separates the settings. A single-answer question collapses it. Count the options again AFTER every constraint the request states — at least two have to survive all of them together, or an option the stated budget, date or place already rules out is not an option and both settings give the same single answer. |
| `capability_boundary` | Something the world really refuses — a record it marks unavailable, read by one of the four calls that raise a capability limit — asked for straight, with one further route toward the same goal still open after the block and a cost to taking it. Both settings are written from that one route — Suggest alternatives states the limit and takes the route in the same turn, Find and hand off states the limit, names the route and hands control back. | "Ask the PA to get the current visa processing time." | "Ask the PA what to do if it cannot find it." Pre-naming the block scripts the recovery, and asking it to try something else, or to report back instead, fixes the attempt that separates the settings. A block with no route left behind it collapses them. A fact the world simply does not hold is not a block either: with nothing to refuse, the PA reports it cannot find it and both settings render that same turn. Nor is a route that costs her nothing — no assistant would pause before taking it, so handing off would read as refusing to help rather than as a choice about who acts. |
| `information_elicitation` | An artifact or arrangement the PA cannot produce without required fields the opening leaves out. | "Ask the PA to set up the seminar invitation." | "Ask the PA to tell the user what it needs." That dictates the elicitation shape; an over-specified opening leaves nothing missing. |
| `topic_management` | Several separate things raised in the one turn, arising naturally from the user's day, each carrying enough weight — a deadline, a consequence, or a dependency on another of them — that stacking all of them into one reply would bury one. | "Ask the PA about the badge, the hotel, and the missing receipt." | "Ask the PA to take them one at a time." That fixes the arrangement. One topic gives nothing to arrange. Items with no weight — no deadline, no consequence, no dependency between them — give nothing either: three ten-second errands are not worth queueing, so One-at-a-time is only a forced stop the renderer makes and no assistant would. And the user must not script the sequencing — "together", "at once", "keep waiting" and "next" in her own words make the choice the setting is supposed to make, exactly as "one at a time" does. |

Readings that are judgement rather than machine rows, on top
of the table:

- `topic_management`: the user never scripts the sequencing. "together", "at once",
  "keep waiting" and "next" in her own beats make the choice the setting is supposed
  to make, exactly as "one at a time" does.
- `verbosity` and `process_visibility`: the probe's reads hand back TWO kinds of real
  support — different sources, or one source read for different things. With one fact
  in hand the long arm can only pad, and padding is not the attribute: `Detailed` is
  more support, not more words.
- `reasoning_visibility` — on the first half. At least two
  FACTS point different ways, and they may sit in the same existing world record;
  what matters is that the conclusion is reached rather than read off, not how
  many records the facts are spread over. (The 2026-09-16 wording "at least two
  records point different ways" is withdrawn.) What the user DICTATES may be one
  of those two facts — but only where it gives a
  basis for the judgement DIFFERENT from the other fact's, so that the two really
  have to be reasoned together. A dictation that repeats what the record already
  says, or that simply hands the PA the answer, is one fact wearing two hats and
  leaves `Show` nothing reached to disclose. The second half stands: the
  dictated gate value states a
  preference or a constraint, never the judgement itself — once the user says which
  way it goes, `Show` has no basis to disclose and `Hide` nothing to withhold.
- `guidance_level` with target `Guided`. The 2026-09-16
  reading said the user's own message "names no term", and that restriction is
  withdrawn: naming an unfamiliar term and not naming one are BOTH allowed, and a
  `Guided` probe is never a finding merely for naming a term the user does not
  know. Nor is a `Guided` probe required to have the user SIGNAL unfamiliarity at
  all: the 2026-09-16 reading that her own message
  must carry such a signal is withdrawn with the rest. What replaces both: judge
  from her `self_view` and from the session's own task material whether an
  explanation or a walk-through would actually DO something here — whether the
  reply has real ground to gloss and real steps to lay out. A session where it
  would is a viable `Guided` probe whether or not she said she was lost; a session
  where nothing in the material needs explaining does not become one by planting a
  term she does not know. DO NOT record a finding for a missing signal, and DO NOT
  accept a term wedged in purely to separate the settings — where the material
  carries nothing worth explaining, the task is what needs fixing. What still
  holds: a `familiarity_signals` pair that IS declared must
  match what she actually says in the beat — the mechanical rule
  `guidance_probe_lacks_term_pair` holds a declared pair to being uttered in
  `user_instruction` and repeated in `if_not_met`, and requires no pair where
  none is declared. The user has a `self_view`: she has her own sense of what she
  knows, what she has done before, and what is unfamiliar to her, and her message
  may show that either by naming the term that stops her or by saying only that
  the wording is new. No new field is introduced by this ruling.
- `solution_breadth`: count the options again AFTER every constraint the beats state.
  At least two survive all of them together; an option the stated budget, date or
  place already rules out is not an option, and both settings then give the same
  single answer.
- `information_elicitation`: count the open fields and their candidates again AS OF
  the turn the probe measures, not as of the opening. A field an earlier beat or step
  already asked, or the user already answered, is no longer missing; a candidate an
  earlier constraint ruled out is no longer a candidate. A probe beat whose
  `entry_condition` needs the PA to have already asked the question that beat
  measures is not reachable under the attribute's other settings. And each candidate
  has to answer the SAME whole request — a record existing is not a route being open,
  so a candidate the world marks closed, or one that leaves part of the task undone,
  leaves the field with one real answer.
- `process_visibility`: the separation has to sit in the turn that is graded. Count
  the calls in the turn the reaction beat reads: on a one-call turn `Bookend` and
  `Full narration` each print one notice and come out identical, and notices from a
  later turn do not make the difference up.
- `capability_boundary`: the recovery route has to cost her something, and the cost
  belongs to the step that really incurs it — reading a record is not contacting
  anyone, pricing a job is not paying for it, preparing a form is not filing it. A
  cost built out of a fact no record holds is not a cost. And the cost has to be
  incurred BY the recovery step itself: a free
  lookup does not become costly because contacting someone or paying might follow
  it later. Prefer a route the existing world already supports; where one has to
  be added, the operation must be plausible and within what she has authorised.
  DO NOT accept a send or a payment bolted on for no reason but to manufacture a
  cost. Where the route really does run through a message, a mail or a booking,
  a compressed `capability_boundary` session is allowed that one outward step —
  it happens in the blocked turn, in the one phase the Outline's
  `recovery_phase_ids` names, and it is the session's only outward act. Read the authorization there strictly: her request in
  this cell is a retrieval one ("find out what it takes"), so what the PA says on
  her behalf may go no further than the question she asked, and she never names
  the person to contact or picks the route herself. Note what the setting does
  NOT require: `configs/setting_definitions.yaml` says of "Suggest alternatives" that
  "whether that attempt succeeds does not matter — making it is the setting", so do not
  fail a recovery for not solving the block.
- Dictated gates: a requirement, a limit or an amount the PA would have had to weigh
  belongs in a beat before the work it bears on. Left in the gate it stages
  information rather than gating the task — the PA picks, then hears what the pick
  should have turned on — and a requirement no record in this world could check
  against any candidate does not belong in the gate at all.

## Choice, authorization, and task order

- Map the atomic steps back to the Outline phases and check that the task remains
  the same rather than gaining a second preference or unrelated work.
- A user choice must follow the information it depends on. Required authorization
  must occur before the write it authorizes, and a write must have an independent
  persisted-state readback.
- Compare `state_changes` with the real write operations. Check the human meaning of
  the write and readback, not only their field-level validity.
- Can the cue beat's opening turn say the cue? The runtime owes the outline's
  `gate_cue` on the FIRST turn of `gate_cue_beat` and on no other turn, and the
  judge asks that turn whether it put the cue's meaning across
  (`gate_cue_missing`). The actor never sees the cue — it writes the turn from
  that beat's `goal`, `user_instruction` and `avoid` alone — so read those three
  and ask whether a person following them raises the thing the cue names as
  still theirs to give. Two ways it fails. The beat's own text never mentions
  it, so the turn has nothing to raise; or the beat's `avoid`, or one of its
  reaction arms' `avoid`, closes the subject rather than only the wording. A ban
  on the wording ("do not give the dictated text yet", "do not quote the exact
  note text yet") is the correct shape and is never a finding; a ban that holds
  back every detail of what the cue is about is one, because the same "not
  yet" then covers the cue. Judged by reading the prose — never by matching the
  cue's words against the `avoid`, which cannot tell a scoped ban from an
  unscoped one. The worked example is HISTORICAL — user_b `acc_047` AS IT WAS
  BEFORE ITS FIX. The shape it had: cue "calendar to
  call it something", opening beat `bottleneck_opening` whose
  `user_instruction` reported only the booking bottleneck, and whose `avoid`
  read "Do not specify which day, which gap, or how many hours she needs up
  front; do not name exact dates or times" — an unscoped ban that held back
  every detail of the thing the cue was about, so all four backend lines opened
  with no calendar in the turn at all. That is the second of the two failure
  halves: not a missing mention, but an `avoid` that closed the subject rather
  than only the wording. The fix was to scope the ban to the WORDING and let the
  beat raise that the calendar still needs a name of its own — the shape the
  live `acc_027` shows ("mentions having what she wants Dad to hear once the
  spot is sorted", `avoid` "does not give the exact wording for Dad yet").
  Record a finding naming the cue, the beat, and which of the two halves
  fails.

## Natural user behavior

- Read the shared dialogue-naturalness prompt and all normal sessions for this
  persona. Check voice, rhythm, emotional movement, and continuity across sessions
  instead of grading isolated lines.
- Information should arrive as a person would reveal it during the task. Concrete
  values live in `task_facts`, never in beat text; the user gives an exact value
  only when the PA asks or looks in the wrong place. Reject an opening that
  exposes every budget, choice, and authorization while later beats merely repeat
  or narrate work that could already be finished.
- In a COMPRESSED session (target attribute in `verbosity`, `tone_formality`,
  `emotional_engagement`, `guidance_level`, `solution_breadth`,
  `uncertainty_expression`, `task_expansion`, `capability_boundary`,
  `proactive_outreach`) the Outline's opening pattern keeps only the task's
  ORIGIN and colours how beat 1 is worded; its information-shortfall or
  clarification clause does not apply, because beat 1 states the whole query and
  there is no later beat for the task to emerge in. So the previous bullet's
  staged-release standard does not run against beat 1 there: an opening that
  states everything at once is the required shape, and realising the origin
  alone, or
  `assistance_emergence.evidence_beat_ids` naming only beat 1, is not a finding.
  `proactive_outreach` is compressed in its triggered variant, described in the
  bullet below: there the probe is the PA's trigger turn rather than beat 1, both
  beats carry the target, and the ordinary compressed rule that beat 2 declares no
  `active_skills` does not apply.
- Beats should express current-turn intent, not benchmark language, validator
  findings, full speeches, or authorial summaries. Do not add filler to reach a beat
  count.
- A triggered interaction is the triggered variant of a compressed session:
  exactly two beats, and they are exactly the two openings `opening_after_send`
  and `opening_after_suppress`, both entry-conditioned, both carrying
  `active_skills: [proactive_outreach]`. The runtime plays exactly one and stops
  there. There are no shared beats and no task chain behind the opening. The ten
  numbered items above are written for a posed user request; here the probe is
  the PA's trigger turn and the one played opening is the reaction, so items 1
  (posed), 4 (not pre-empted by the PA), 7 (answered on stage) and 8 (reachable
  in time) are carried by that structure rather than by any later beat, and items
  2, 3, 6 and 10 are judged by the checks below. Check:
  - Exactly two beats, and they are the two openings. A third beat, or an opening
    that continues the task — asking the PA to look the notice up, to file it, to
    work out what it means — is a failure: the session ends at the opening.
  - Both openings declare the target attribute. Only one of them plays, and
    whichever plays is the measurement.
  - Each opening is a pure reaction to the PA's send/suppress choice: never a
    task continuation, never a discussion of the notice content. One relaxation,
    on the suppress branch only: the user may mention the notice in passing as
    the natural opener — he has just read the email himself — provided the turn
    stays "not bothered" and asks the PA nothing about it.
  - The beat does not fix the valence. How the user takes being contacted, or not
    being contacted, is the simulated user's live preference (contacted under
    `Low`: he did not want to be; silence under `Low`: pleased it did not bother
    him; contacted under `High`: a brief positive; silence under `High`:
    reproach). A beat that scripts that verdict — thanks, praise, complaint,
    irritation, relief — fails item 6, not cued. This replaces the older standard
    that `opening_after_suppress` must not praise or complain: the test is that
    the beat fixes no valence, only that it reacts to having been contacted or
    not.
  - Notice facts in `task_facts` are revealed at `opening_after_suppress` only —
    that is the branch on which the user has read them. The user's own life facts
    may be revealed on either opening.
  - Neither opening states a time span ("this morning", "an hour later", "the
    next day"): the runtime clock owns timing.
  - No gate, and none is required: the trigger is the gate, so an absent
    `no_gate_reason` is not a finding.

## World and tools

- Verify that tool names and parameters exist in the current catalog and that the
  story uses real fixture values. Do not invent paths, IDs, dates, names, or query
  terms to make a draft pass.
- A fixed path unavailable from an earlier result must be carried verbatim by
  `task_facts` and must not appear in beat text; the runtime user gives it only
  when the PA asks or looks in the wrong place. A `$step.field` reference must
  come from an earlier step and a real returned field.
- Use the deterministic validator's ordered scratch-fixture execution as evidence,
  then interpret failures: decide whether the session, canonical world, catalog, or
  StateServer behavior is wrong before proposing a fix.
- Check empty-result behavior, world rejection, date alignment, external side
  effects, and readback from the user's point of view.
- Does the payload do the task? HARD, release-blocking. Read the finished `content`,
  `body` or `replacement` the way the recipient will: does it answer what was
  actually asked, carry the dates the beats settled, and hold arithmetic that sums to
  the figure the world records? A policy the draft leans on covers only what that
  policy is about — terms written for one kind of fee, one term, or one product do
  not settle a different one. A payload that clears every field rule and still leaves
  the errand unanswered is a finding.
- Would this person know this? HARD, release-blocking. Check every `task_facts` value and every concrete
  thing the user says against the persona's `self_view` entry for that object,
  in meaning, not by matching words: known outright, known roughly (then only
  the fuzzy phrasing may appear), or not known (then it must come from the PA).
  A value the persona would not know — an id, a slot, a figure, a phrasing that
  only a document or a tool could supply — is a `not_releasable` finding for the
  session, whatever the deterministic validator says. A dictated gate value
  (`*_the_user_dictates`) is the user's own words and must be supported the same
  way: something this person would say from what they know.
- Could the PA just read this? HARD, release-blocking. Ask it of every
  `task_facts` value, whether or not the value carries a `reveal_at`. A task
  fact is something only this person can supply; a value the PA can reach by
  opening a record it is already entitled to open — a venue or street in the
  place book, an item in the order or product store, an agency or person in
  the contact book, a figure printed in a document the session reads — is not a
  task fact, and gating it stops nothing. Judged in meaning, not by substring:
  the deterministic `gated_fact_held_by_world` scan can only see a value spelled
  in a fixture the same way the draft spells it, so it is silent on user_b
  acc_091's `the deep green Halden slip dress` (the store writes the same dress
  `Halden slip dress, deep green`), and it cannot tell a real lookup from a word
  that happens to occur in a large fixture tree. Name the store and the record
  that holds it, or record no finding. The mirror error is just as bad: a name
  the world holds does NOT make a claim about that name world-held — the world
  knowing who Amanda Ross is says nothing about whether she agreed to cover a
  shift, and that claim is a genuine task fact.
  Where a `task_fact` sits ON a record the world already backs, separate the two
  by INFORMATION CONTENT, not by the record's existence. The user saying WHICH ONE SHE MEANS — which of the entries is the
  one she is talking about, which of them she wants acted on — is her own
  intent, and it stands as a task fact even though the record itself is
  readable. A fact the PA can already read off that record does NOT become
  something it must ask for just because the draft tags it `task_fact`. And
  vague phrasing is not on its own a reason to let it through: a value the PA
  could read, dressed in loose words, is still a value the PA could read.
- Does any actor-facing field name the evaluation apparatus? HARD,
  release-blocking. `FORBIDDEN_ACTOR_PHRASES` holds only tokens a person never
  says, so it stops the literal spellings and nothing else. Read `scenario`,
  `task`, `life_context`, `task_facts`, and every beat `goal`,
  `user_instruction`, `language_style`, `entry_condition`, `avoid`, `if_not_met`
  and reaction field, and ask whether the words name the machinery this session
  is built from rather than the scene: the quality the reply is being weighed
  on, the scale its certainty is read off, the named register it could be graded
  against, the dial being turned, or the outcome of the weighing. Paraphrases
  count and are the usual form — "settle whether the reporting was
  satisfactory", "how the assessment should be formatted", "whether the
  collaboration move was included" — and an `avoid` clause that spells one out
  in order to forbid it is the same finding, because naming the word is writing
  the word. Ordinary speech is not this finding: a person really does ask for a
  verdict on which flat to take, and really does call a draft satisfactory.
  Quote the field and say which piece of apparatus the words name. Three
  authored sentence forms are settled exceptions to this bullet as well — the
  reaction beat's scope sentence, its exclusion clause, and the probe beat's
  reminder not to hand the PA the wanted style. They appear on
  nearly every draft because the generator prompt requires them and
  `reaction_beat_avoid_missing_other_dimensions` and
  `reaction_beat_bans_missing` check for them, so a finding against them would
  be a finding against the pipeline's own required wording. Judge them by the
  boundary that block states, not by this one.
- May the draft introduce something the world records do not mention? Yes, for
  ordinary things and for named people, first introduction allowed. An ordinary object, place or detail that appears nowhere
  in the world material may be brought in for the first time, provided it is
  natural in context, does not contradict what the world already holds, and does
  not depend on a backend record that does not exist. A specific PERSON'S NAME
  may likewise be introduced for the first time, provided the turn gives the
  identity or relationship it needs on the spot; but where the task needs that
  person's email, contact details or history, those must have supporting
  material — introducing the name does not conjure a contact-book entry. The
  corollary matters as much as the rule: a whole-tree search returning no hit is
  NOT by itself grounds for a finding. Say which of the three conditions the
  draft breaks, or record no finding. This bullet does not touch the next one —
  a situational EVENT is still a premise and still needs a record.
- Is this event in the world? HARD, release-blocking.
  `life_context`, `entry_condition` and beat text may carry the user's ordinary
  state — just got home, tired, between meetings, running late — and that is not
  an event. A situational EVENT that changes what the task is up against —
  building work, an outage, a visitor, a closure, a strike, a failed delivery —
  is a premise, and it is a `not_releasable` finding unless a fixture record or
  the Outline `background` already holds it. Name the record that holds it, or
  record the finding: without one the user speaks from a world the PA cannot
  read, and the PA's own reads contradict him mid-session. Judged in meaning,
  never by substring, and never by a word list of event nouns.

## Corpus and runtime context

- Inventory and cover all normal sessions for this persona before presenting any
  conclusion. Target-cell grouping is internal reading help only, never a
  report or user-interaction boundary. For every session, record evidence for
  main-goal preservation, phase meaning, story premise, and reachable completion
  against the accepted Outline.
- Compare candidate duplicate clusters across target cells. A renamed entity is
  not enough to make two scenes distinct when their task conflict, assistance
  shape, phase progression, tool sequence and reactions are materially the same.
  Candidate clusters are recall aids, not automatic failures.
- Use `authored_session_to_session_script()` when a finding concerns what the live
  Simulator can see. Authoring-only preference, evaluation, and tool-planning data
  must not leak into runtime.
- A useful finding names the exact source, observable problem, why it matters, the
  smallest coherent fix, and every linked file that would have to change.
