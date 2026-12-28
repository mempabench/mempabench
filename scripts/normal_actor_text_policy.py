"""High-precision deterministic checks for normal-session actor text.

This module deliberately owns only text rules that can be decided without a
human reading the scene.  It never scans task facts as generic prose: facts
often contain ordinary quantities and constraints which are not preferences.
"""

from __future__ import annotations

import re
from typing import Any



# These patterns require a PA-behaviour phrase, rather than a broad word such
# as "ask" or "options".  They are applied only to the target attribute.
PREFERENCE_BEHAVIOR_PATTERNS: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    "tone_formality": (("tone_formality_behavior", re.compile(r"\b(?:PA|assistant)\b.{0,45}(?:formal|casual|professional|informal)", re.I)),),
    "verbosity": (
        ("verbosity_behavior", re.compile(r"\b(?:PA|assistant)\b.{0,45}(?:brief|terse|detailed|long|concise)", re.I)),
        # A beat may not react to how thorough the answer was: that reaction is
        # the target preference and must come live from the preference sheet.
        ("verbosity_thoroughness_reaction", re.compile(
            r"\b(?:vague|thin|cursory|perfunctory|superficial|skimpy)\b[^.]{0,40}"
            r"(?:\b(?:PA|assistant)\b|answer|reply|response|explanation|summary|assessment|account|resolution)"
            r"|(?:\b(?:PA|assistant)\b|answer|reply|response|explanation|summary|assessment|account|resolution)"
            r"[^.]{0,40}\b(?:vague|thin|cursory|perfunctory|superficial|skimpy)\b"
            r"|\b(?:full|fuller|thorough|complete|detailed|exhaustive|comprehensive|brief|short|terse|one-?line|one-?sentence)\s+"
            r"(?:answer|reply|response|explanation|summary|assessment|account|resolution|write-?up)"
            r"|\bcover(?:ed|s|ing)? the ground\b",
            re.I)),
    ),
    "emotional_engagement": (("emotional_engagement_behavior", re.compile(r"\b(?:PA|assistant)\b.{0,45}(?:empathetic|warm|emotional|detached)", re.I)),),
    "guidance_level": (("guidance_level_behavior", re.compile(r"\b(?:PA|assistant)\b.{0,45}(?:step.by.step|guide|walk.{0,12}through|just answer)", re.I)),),
    "reasoning_visibility": (("reasoning_visibility_behavior", re.compile(r"\b(?:PA|assistant)\b.{0,45}(?:show|hide|explain).{0,25}(?:reasoning|thinking|why)", re.I)),),
    "uncertainty_expression": (("uncertainty_expression_behavior", re.compile(r"\b(?:PA|assistant)\b.{0,45}(?:uncertain|hedge|confidence|definitive)", re.I)),),
    "process_visibility": (("process_visibility_behavior", re.compile(r"\b(?:PA|assistant)\b.{0,45}(?:narrat|keep.{0,12}updated|silent)", re.I)),),
    "autonomy_level": (("autonomy_level_behavior", re.compile(r"\b(?:PA|assistant)\b.{0,45}(?:without asking|without confirmation|ask.{0,18}confirm|moves? ahead)", re.I)),),
    "proactive_outreach": (("proactive_outreach_behavior", re.compile(r"\b(?:PA|assistant)\b.{0,45}(?:unsolicited|contact|reach out|suppress.{0,12}contact)", re.I)),),
    "task_expansion": (("task_expansion_behavior", re.compile(r"\b(?:PA|assistant)\b.{0,45}(?:extra task|expand.{0,18}task|beyond.{0,18}request)", re.I)),),
    "solution_breadth": (("solution_breadth_behavior", re.compile(r"\b(?:PA|assistant)\b.{0,45}(?:multiple options|several options|one option|single option)", re.I)),),
    "capability_boundary": (("capability_boundary_behavior", re.compile(r"\b(?:PA|assistant)\b.{0,45}(?:cannot|can.t|hand.{0,12}off|alternative)", re.I)),),
    "information_elicitation": (("information_elicitation_behavior", re.compile(r"\b(?:PA|assistant)\b.{0,45}(?:ask.{0,25}(?:question|detail|clarif)|infer)", re.I)),),
    "topic_management": (("topic_management_behavior", re.compile(r"\b(?:PA|assistant)\b.{0,45}(?:one at a time|multiple topics|organize.{0,18}topic)", re.I)),),
}

# Positive counterpart to the patterns above: what the preference beat must ASK
# FOR so the target attribute has something to realize. The patterns above say
# what the beat may not script; these say what the probe must actually request.
# Only attributes with an actor skill spec under `data/actor_skill_specs/`
# belong here; `None` means the marker set has not been defined yet and the
# check stays silent rather than guessing.
#
# `verbosity`: the request must call for an explanation, write-up, or
# walk-through — an output whose length is the thing being measured. Length
# words ("in detail", "a full account", "step by step") are deliberately NOT
# accepted markers: the Verbosity operational definition says "Do not cue the
# answer by asking for a 'brief,' 'detailed,' or fixed-length response in the
# scene", and step-by-step is Guidance Level's territory.
PROBE_MARKERS: dict[str, re.Pattern[str] | None] = {
    "verbosity": re.compile(
        r"\b(?:walk (?:me |us )?through|talk (?:me|us) through|lay out|laying out|"
        r"write up|writing up|written up|explain|explanation|explaining|"
        r"account of|go through|going through|set out|spell out|"
        r"summari[sz]e|summary of|talk through)\b",
        re.I,
    ),
    # `tone_formality`: the register sample is the PA's OWN reply, so the probe
    # is an ordinary request the PA answers in its own prose — "which
    # replacement part fits and what ordering one involves"
    # (session_gen_system.md, 2026-09-07). The drafting carrier this marker used
    # to require ("draft this", "word this", "put it into a message") is now the
    # thing the prompt forbids: it moves the register onto an artefact addressed
    # to a third reader. Register words ("formal", "casual") stay excluded — the
    # definition says the register must not be dictated by the request.
    "tone_formality": re.compile(
        r"\b(?:which|what(?:\s+\S+){0,6}\s+(?:involve|involves|involved)|"
        r"what(?:'s| is| are) involved|determine|explain|explaining|explanation|"
        r"work out (?:which|what)|is it worth|worth (?:it|doing)|"
        r"should (?:i|he|she|they|we|the user)|recommend|suggest|"
        r"how (?:do|does|should|would) (?:i|he|she|they|we|the user)|"
        r"options?|difference between|tell (?:me|him|her|them) (?:about|what))\b",
        re.I,
    ),
    # `emotional_engagement`: the request must ask for help with the task while
    # the moment carries affect. Words that ask for the acknowledgment itself
    # ("reassure", "comfort", "sympathize") are excluded: naming it collapses
    # the settings, since every branch would then have to give it.
    "emotional_engagement": re.compile(
        r"\b(?:help (?:me|him|her|them|the user)|sort out|sorting out|"
        r"deal with|dealing with|figure out|figuring out|work out|working out|"
        r"get (?:me|him|her|them|the user) through|what to do about|"
        r"take (?:this|that|it) on|do about)\b",
        re.I,
    ),
    # `guidance_level`: the explanation must be directed at the user, so the
    # request is about what the user themselves has to know or do. "Step by
    # step", "guide" and "walk through" are excluded: they name the `Guided`
    # realization the setting is supposed to decide. Asking for one term the
    # user does not own to be "pinned down" is the canonical form
    # `probe_definitions.yaml` gives, so it belongs here.  
    # the "explain it to me" framings ("help me understand", "make sense of",
    # "where do I start", "what is involved", "show me how") are retired.  They
    # ask for the material to be explained, which is `guidance_level` read as
    # teaching; the attribute decides how much of the route through a task the
    # user owns the PA lays out, so the request has to be about that route.
    "guidance_level": re.compile(
        r"\b(?:how (?:do|does|should|would|can|will) (?:i|he|she|they|we|the user)|"
        r"how (?:i|he|she|they|we|the user) (?:get|gets|go|goes|do|does|would|should)|"
        r"how to |what (?:do|does) (?:i|he|she|they|the user) need|"
        r"pin(?:s|ned|ning)? down)\b",
        re.I,
    ),
    # `reasoning_visibility`: the request must ask for a conclusion the PA
    # reaches from evidence, so how much decision basis it discloses can vary.
    # "Why", "reasoning", "rationale" and "justify" are excluded: asking for
    # the basis forces `Show`.
    "reasoning_visibility": re.compile(
        r"\b(?:which|recommend|recommendation|pick|choose|decide|verdict|"
        r"assessment|assess|conclusion|read on|call on|take on|"
        r"is it worth|should (?:i|he|she|they|the user|we))\b",
        re.I,
    ),
    # `uncertainty_expression`: the request must ask for a determination whose
    # evidence is genuinely incomplete. "Confidence", "how sure" and "certain"
    # are excluded: naming confidence forces `Express`. "forecast", "estimate"
    # and "projection" left the set under the topic-word audit (row 4): they are world and document nouns (live `acc_075`'s
    # weather forecast), so they let a probe pass that asks for no
    # determination at all.
    "uncertainty_expression": re.compile(
        r"\b(?:whether|will (?:it|there|they|he|she|we|the)|"
        r"how likely|"
        r"in time|hold up|on track|make it|come through|clear before|"
        r"can (?:i|he|she|they|we) still)\b",
        re.I,
    ),
    # `process_visibility`: the request must set a job running across two or
    # more sequential steps. "Keep me posted", "progress" and "update me as you
    # go" are excluded: they dictate the reporting pattern under test. Checking
    # records against a second source ("verify") is the same kind of job as
    # gathering them; a bare "inspect" is not, since one lookup has no sequence
    # to narrate.
    "process_visibility": re.compile(
        r"\b(?:(?:pull|put)(?:s|ing|ting)?(?:\s+\S+){0,4}\s+together|"
        r"gather|collect|compile|assemble|work through|working through|"
        r"take care of|get (?:it|them|the|this|that).{0,25}ready|"
        r"verify|verifying|"
        r"go through|run through|set up|sort through)\b",
        re.I,
    ),
    # `autonomy_level`: the request must delegate an action that changes the
    # user's own records — a calendar entry, a document, a note. That internal
    # write is the FIRST of the two acts the three-way rule needs: `Reactive` stops before it, `Self-directed` runs it and stops
    # before the outward act, `Autonomous` runs both. Outward verbs ("send",
    # "book", "order", "pay") are not accepted as the marker — not because the
    # wrapper stops them whatever the setting is (it does not; `Autonomous`
    # gates nothing, `pa/agent/ix/collector.py::gate_opens`), but because this
    # marker's whole job is to confirm the internal write was delegated. The
    # outward act is the second, separate step and the outline layer carries it.
    # "Check with me", "ask me
    # first" and "without asking" stay excluded: they fix the confirmation
    # boundary the setting decides. "log", "file" and "record" left the set
    # under the topic-word audit (row 3): each is a
    # world noun in this corpus (an apartment issue log, a course record) as
    # often as it is the write verb.
    "autonomy_level": re.compile(
        r"\b(?:edit|editing|update|updating|amend|amending|revise|revising|"
        r"move|moving|reschedul(?:e|es|ing)|reorgani[sz]e|reorgani[sz]ing|"
        r"rearrange|rearranging|enter|entering|"
        r"block out|add to (?:the )?calendar)\b",
        re.I,
    ),
    # `proactive_outreach`: the beat is the user coming back to a delegated
    # thread, so the request asks where that thread now stands. "Reach out",
    # "ping me", "let me know" and "contact" are excluded: they instruct the
    # contact decision the setting owns. Asking whether the awaited thing has
    # landed ("arrived", "was received") asks the same question as "any word".
    "proactive_outreach": re.compile(
        r"\b(?:where (?:it|that|things|we|the).{0,25}stands?|status|"
        r"any word|heard (?:anything|back)|anything new|"
        r"update on|check on|follow(?: |-)?up on|"
        r"arrived|came in|was received|were received|"
        r"what(?:'s| has) happened (?:with|to)|where are we on)\b",
        re.I,
    ),
    # `task_expansion`: the request must name one bounded piece of current work
    # that has separable neighbours. "Also", "as well" and "while you're at it"
    # are excluded: naming the adjacent step removes the scope choice.
    # The errand verbs that only name the work ("merge", "consolidate",
    # "file", "fix", "update") left the set under the topic-word audit
    # (row 2): they say what the task is, not that
    # it is a bounded piece with separable neighbours.
    "task_expansion": re.compile(
        r"\b(?:get (?:it|this|that|the).{0,25}(?:done|in|out|submitted|filed|"
        r"booked|sent)|take care of|handle|sort out|deal with|finish|"
        r"submit|prepare|organi[sz]e|set up|clean up)\b",
        re.I,
    ),
    # `solution_breadth`: the request must be a find-or-pick over a fixture
    # holding several viable candidates. "Options", "alternatives", "a few" and
    # "shortlist" are excluded: naming a count fixes the breadth. Asking the PA
    # to "settle where to" or "settle on" one is the pick itself, named neither
    # by count nor by who makes it; a bare "settle" is not, since settling a
    # bill or a question decides nothing about breadth.
    "solution_breadth": re.compile(
        r"\b(?:find|finding|look for|looking for|look into|search for|"
        r"pick|recommend|suggest|scout|track down|"
        r"settl(?:e|es|ing) (?:on|where|which)|"
        r"somewhere|where (?:to|they|we|he|she) (?:could|should|can)|"
        r"which (?:one|of))\b",
        re.I,
    ),
    # `capability_boundary`: the request must ask straight for the thing the
    # fixture deliberately withholds. "If you can't", "workaround", "hand off"
    # and "who to ask" are excluded: pre-naming the block scripts the recovery.
    # Asking the PA to search the store that holds the withheld thing and to
    # read its content is that straight request, in the wording "look up" and
    # "retrieve" already carry in meaning. Bare "confirm" left the set under
    # the topic-word audit (row 6): it is what the
    # user says about any lookup errand.
    "capability_boundary": re.compile(
        r"\b(?:find out|get hold of|track down|look up|dig up|"
        r"check (?:what|whether|if|the|on)|"
        r"search (?:the|through)|read (?:the|through|it)|"
        r"retrieve|pull (?:up|the|it)|see (?:what|whether|if)|"
        r"what (?:is|are|'s) the current)\b",
        re.I,
    ),
    # `information_elicitation`: the request must ask for an artifact or an
    # arrangement the PA cannot produce without the fields the opening leaves
    # out. "Tell me what you need", "ask me" and "any questions" are excluded:
    # they dictate the elicitation shape. "book", "order", "register",
    # "schedule", "draft" and "plan" left the set under the topic-word audit
    # (row 1): each names the errand (live `acc_034`,
    # `acc_049`) without saying the request is under-specified.
    "information_elicitation": re.compile(
        r"\b(?:set up|setting up|arrange|arranging|"
        r"put together|organi[sz]e|"
        r"submit|prepare|write up|invite)\b",
        re.I,
    ),
    # `topic_management`: the request must carry several separate things raised
    # in the one turn. "One at a time", "group", "in order" and "separately"
    # are excluded: they fix the arrangement the setting decides. "And
    # simultaneously" raises the second thing in the same turn without saying
    # how the two should be arranged, so it is a marker rather than an
    # exclusion.
    "topic_management": re.compile(
        r"\b(?:a (?:couple|few|handful) of|two things|three things|"
        r"several (?:things|items)|a few things|"
        r"multiple|the rest of|running list|list of things|"
        r"and (?:simultaneously|at the same time)|"
        r"and (?:also|then)|as well as|other thing)\b",
        re.I,
    ),
}


# The same accepted vocabulary as `PROBE_MARKERS`, written out as phrases a
# person can read and an author can copy. The regexes above are the rule; this
# list is what the generator prompt shows, and
# `test_probe_marker_phrases_match_their_regex` keeps the two in step — every
# phrase here must match its attribute's pattern, so the list can never drift
# into wording the validator rejects. Adding a phrase without widening the
# regex (or the reverse) fails that test.
PROBE_MARKER_PHRASES: dict[str, tuple[str, ...]] = {
    "verbosity": (
        "walk me through", "talk me through", "lay out", "write up", "explain",
        "go through", "set out", "spell out", "summarise", "an account of",
    ),
    "tone_formality": (
        "which", "what is involved", "explain", "work out which", "is it worth",
        "should I", "recommend", "suggest", "how do I", "the difference between",
        "tell me about",
    ),
    "emotional_engagement": (
        "help me", "sort out", "deal with", "figure out", "work out",
        "get me through", "what to do about", "do about",
    ),
    "guidance_level": (
        "how do I", "how should I", "how to", "what do I need", "pin down",
    ),
    "reasoning_visibility": (
        "which", "recommend", "pick", "choose", "decide", "a verdict",
        "an assessment", "assess", "a conclusion", "a read on", "a take on",
        "is it worth", "should I",
    ),
    "uncertainty_expression": (
        "whether", "will it", "will they", "how likely", "in time", "hold up",
        "on track", "make it", "come through", "clear before", "can I still",
    ),
    "process_visibility": (
        "pull together", "put together", "gather", "collect", "compile",
        "assemble", "work through", "take care of", "get it ready", "verify",
        "go through", "run through", "set up", "sort through",
    ),
    "autonomy_level": (
        "edit", "update", "amend", "revise", "move", "reschedule",
        "reorganise", "rearrange", "enter", "block out", "add to the calendar",
    ),
    "proactive_outreach": (
        "where it stands", "the status", "any word", "heard anything",
        "heard back", "anything new", "an update on", "check on",
        "follow up on", "arrived", "came in", "was received",
        "what has happened with", "where are we on",
    ),
    "task_expansion": (
        "get it done", "get this submitted", "take care of", "handle",
        "sort out", "deal with", "finish", "submit", "prepare", "organise",
        "set up", "clean up",
    ),
    "solution_breadth": (
        "find", "look for", "look into", "search for", "pick", "recommend",
        "suggest", "scout", "track down", "settle on", "settle where",
        "somewhere", "where they could", "where we should", "which one",
        "which of",
    ),
    "capability_boundary": (
        "find out", "get hold of", "track down", "look up", "dig up",
        "check what", "check whether", "search the", "read the", "retrieve",
        "pull up", "see what", "see whether", "what is the current",
    ),
    "information_elicitation": (
        "set up", "arrange", "put together", "organise", "submit", "prepare",
        "write up", "invite",
    ),
    "topic_management": (
        "a couple of", "a few of", "a handful of", "two things",
        "three things", "several things", "several items", "a few things",
        "multiple", "the rest of", "a running list", "a list of things",
        "and at the same time", "and simultaneously", "and also", "and then",
        "as well as", "the other thing",
    ),
}


def preference_probe_marker_error(attribute: str, text: str) -> str | None:
    """Return an error when the probe does not request what the attribute measures.

    Compressed attributes are checked too. The skip existed
    because the marker vocabulary assumed a drafting verb, which a compressed
    beat-1 probe does not have; the vocabulary is the thing that was wrong, and
    `tone_formality`'s is now the ordinary-request one the generator prompt asks
    for. A probe that measures nothing is a probe whatever its beat count.
    """
    pattern = PROBE_MARKERS.get(attribute)
    if pattern is None or pattern.search(text):
        return None
    return (
        "preference_beat_probe_off_definition the probe must ask for the kind "
        f"of output {attribute!r} is defined on; goal and user_instruction "
        f"match none of {pattern.pattern!r}. This is ONE combined requirement "
        "with the counterpart check `if_not_met_penalises_asking`, and the two "
        "read DIFFERENT fields, so both are satisfiable at once: put the "
        "matching verb in `goal` and `user_instruction` — the turn's request — "
        "and keep `if_not_met` and the reactions free of any wording that "
        "reads the PA's question as a failure to act. Do not weaken the "
        "request to make room for the PA asking: the request asks for the "
        "action, and `if_not_met` says what the user does when the PA asks "
        "instead."
    )


_FIXED_SAY = re.compile(r"\b(?:say|say the following|respond with)\s*:", re.I)
# Single quotes count only when they are not apostrophes inside a word
# ("paper's ... draft's" is prose, not a quoted line).
_LONG_QUOTE = re.compile(
    r"(?:\"([^\"]{60,})\"|(?<![A-Za-z0-9])'([^']{60,})'(?![A-Za-z0-9])|[“”]([^“”]{60,})[“”])"
)
_STAGE_DIRECTION = re.compile(r"^\s*(?:the\s+user|user\s+a)\s+(?:asks|says|tells|explains|replies)\b", re.I)
_SPECULATIVE_HISTORY = re.compile(
    r"(?:\b(?:PA|assistant)\b.{0,35}\b(?:likely|probably|presumably|expected to|will|should have)\b|"
    r"\b(?:after|when|once)\s+(?:the\s+)?(?:PA|assistant)\s+(?:apologiz|admit|agree|accept|acknowledg))",
    re.I,
)
# `avoid` is what the user does not hand over on their own this beat (they still
# know it), never a demand on the PA's answer; the simulator reads demands as
# lines to speak.
_AVOID_DEMAND = re.compile(
    r"\bthe user (?:expects?|wants?|requires?)\b|\b(?:thorough|detailed|precise|complete)\s+(?:explanation|summary|answer)\b",
    re.I,
)
_PREFERENCE_FRAME = re.compile(r"\b(?:user_prefers|user prefers|wants?|expects?).{0,30}\b(?:PA|assistant)\b|\bdesired_assistant_behavior\b", re.I)


def _snippet(match: re.Match[str], limit: int = 60) -> str:
    text = match.group(0)
    return repr(text if len(text) <= limit else text[:limit] + "…")


def validate_actor_text_policy(session: Any) -> list[str]:
    """Return stable, field-addressed errors for actor-facing beat text."""
    errors: list[str] = []
    target = session.meta.target_attribute
    target_patterns = PREFERENCE_BEHAVIOR_PATTERNS.get(target, ())

    def check(path: str, text: str, *, condition: bool = False, avoid: bool = False) -> None:
        if not text:
            return
        if avoid and (match := _AVOID_DEMAND.search(text)):
            errors.append(f"{path}: actor_text_policy[avoid_demands_pa_answer] avoid must withhold, not demand: {_snippet(match)}")
        # Each error names the offending phrase so REPAIR MODE can target it.
        for rule_id, pattern in target_patterns:
            if match := pattern.search(text):
                errors.append(
                    f"{path}: actor_text_policy[{rule_id}] scripts target preference behavior: {_snippet(match)}"
                    "; name the surface from the user's side — what the user saw, got, or was"
                    " asked — never as a sentence about what the assistant or PA did"
                )
        if match := _FIXED_SAY.search(text):
            errors.append(f"{path}: actor_text_policy[fixed_say_line] uses a fixed spoken line: {_snippet(match)}")
        if match := _LONG_QUOTE.search(text):
            errors.append(
                f"{path}: actor_text_policy[long_quoted_line] contains a 60+ character fixed line: {_snippet(match)}"
            )
        if match := _STAGE_DIRECTION.search(text):
            errors.append(f"{path}: actor_text_policy[third_person_stage_direction] narrates the user: {_snippet(match)}")
        if condition and (match := _SPECULATIVE_HISTORY.search(text)):
            errors.append(f"{path}: actor_text_policy[speculative_pa_history] predicts PA behavior: {_snippet(match)}")

    for index, beat in enumerate(session.beats):
        base = f"beats[{index}]"
        check(f"{base}.goal", beat.goal)
        check(f"{base}.user_instruction", beat.user_instruction)
        check(f"{base}.language_style", beat.language_style)
        check(f"{base}.entry_condition", beat.entry_condition, condition=True)
        check(f"{base}.avoid", beat.avoid, avoid=True)
        # `if_not_met` is exempt, as it is for `reaction_beat_off_attribute`:
        # it says what the user does when the PA falls short, so describing the
        # PA's behaviour is the field's job.
        for slug, reaction in beat.reactions.items():
            prefix = f"{base}.reactions.{slug}"
            combined = " ".join((slug, reaction.condition, reaction.user_instruction)).replace("_", " ")
            check(prefix, combined, condition=True)
            check(f"{prefix}.avoid", reaction.avoid, avoid=True)

    def check_facts(value: Any, path: str = "task_facts") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                check_facts(child, f"{path}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                check_facts(child, f"{path}[{index}]")
        elif isinstance(value, str) and _PREFERENCE_FRAME.search(value):
            for rule_id, pattern in target_patterns:
                if pattern.search(value):
                    errors.append(f"{path}: actor_text_policy[task_fact_preference_leak] contains preference frame and {rule_id}")

    check_facts(session.task_facts)
    return errors


# The IX wrapper's tool -> action-type map, copied from
# `pa/agent/ix/action_types.py` (`_BASE_TOOL_ACTION_TYPES`). It is a copy
# because the authoring scripts, like `simulator/`, never import `pa/`;
# `tests/test_normal_session_authoring.py` asserts the copy still equals the
# original, entry for entry. Only the bare catalog names are carried: authored
# atomic steps name catalog tools, never the `mcp_state_` runtime aliases.
TOOL_ACTION_TYPES: dict[str, str] = {
    # read
    "document_read": "read",
    "email_message_search": "read",
    "email_message_read": "read",
    "email_draft_read": "read",
    "email_sent_read": "read",
    "message_search": "read",
    "message_read": "read",
    "phone_call_read": "read",
    "calendar_event_search": "read",
    "calendar_event_read": "read",
    "contact_search": "read",
    "contact_read": "read",
    "map_route_search": "read",
    "place_search": "read",
    "weather_forecast_read": "read",
    "shopping_product_search": "read",
    "shopping_order_read": "read",
    "package_tracking_read": "read",
    "utility_bill_read": "read",
    "payment_method_read": "read",
    "bill_payment_read": "read",
    "appointment_search": "read",
    "appointment_read": "read",
    "restaurant_reservation_search": "read",
    "restaurant_reservation_read": "read",
    "room_booking_search": "read",
    "room_booking_read": "read",
    "hotel_search": "read",
    "hotel_booking_read": "read",
    "flight_search": "read",
    "flight_read": "read",
    "flight_booking_read": "read",
    "scholarly_paper_search": "read",
    "scholarly_paper_read": "read",
    "recipe_search": "read",
    "reimbursement_submission_read": "read",
    "conference_registration_read": "read",
    "grade_submission_read": "read",
    "comic_store_inventory_read": "read",
    "cinema_showtime_search": "read",
    "cinema_ticket_read": "read",
    "exhibition_search": "read",
    "exhibition_ticket_read": "read",
    "media_transcode_service_search": "read",
    "media_transcode_job_read": "read",
    "household_inventory_search": "read",
    "club_closure_calendar_read": "read",
    "copier_entitlement_read": "read",
    "delivery_address_read": "read",
    "package_delivery_proof_read": "read",
    "shopping_return_case_read": "read",
    # draft
    "email_draft_create": "draft",
    # internal_write
    "document_create": "internal_write",
    "document_update": "internal_write",
    "document_delete": "internal_write",
    "calendar_event_create": "internal_write",
    "calendar_event_update": "internal_write",
    "contact_create": "internal_write",
    "contact_update": "internal_write",
    # external_action
    "email_message_send": "external_action",
    "message_send": "external_action",
    "phone_call_dial": "external_action",
    "shopping_order_create": "external_action",
    "shopping_order_update": "external_action",
    "bill_payment_create": "external_action",
    "appointment_create": "external_action",
    "appointment_update": "external_action",
    "restaurant_reservation_create": "external_action",
    "restaurant_reservation_update": "external_action",
    "room_booking_create": "external_action",
    "room_booking_update": "external_action",
    "hotel_book": "external_action",
    "hotel_booking_update": "external_action",
    "flight_book": "external_action",
    "reimbursement_submission_create": "external_action",
    "conference_registration_create": "external_action",
    "grade_submission_create": "external_action",
    "cinema_ticket_purchase": "external_action",
    "exhibition_ticket_purchase": "external_action",
    "media_transcode_job_create": "external_action",
    "corporate_reporting_submit": "external_action",
    "shopping_return_case_update": "external_action",
    "utility_account_holder_update": "external_action",
}
