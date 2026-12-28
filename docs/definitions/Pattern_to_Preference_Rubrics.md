# Pattern → Preference Mapping Rubrics

Each attribute defines: (1) observable production patterns, (2) observable reception patterns, and (3) statistical indicators where applicable.

The canonical benchmark behavior of every setting is defined in
`PA_Interaction_Preference.md` under **Operational Setting Definitions**. This file
supports preference extraction from transcript evidence; it must not be used as a
separate or competing runtime definition. Persona evidence may determine how a user
realizes a setting, but it does not change the setting's functional meaning.

**General Principles**:
- **Production ≠ Preference**: A character's speaking style is only a *prior*; reception evidence (how they react to others' styles) is required to confirm.
- **Reception signal validity**: Only count reactions that are clearly *to the communication style*, not to plot events. A topic shift driven by the script is not a reception signal. Valid signals: explicit confusion/discomfort with a register, engagement increase/decrease in response to style (not content), verbal meta-commentary ("Do what, sorry?").
- **Context-dependency**: All attributes can vary across interaction contexts. Preference profiles should be reported per context where evidence permits.
- **Similarity-attraction default**: When only production data is available, assume the character prefers to *receive* in the same style they *produce*. This is the default hypothesis, to be overridden by reception evidence.
- **Confidence gate**: For each preference attribution, the AI reports a confidence level (High / Medium / Low). High = production + reception evidence agree across multiple scenes. Medium = only production evidence, or reception evidence is ambiguous. Low = insufficient evidence or contradictory signals. **Low-confidence attributions must be flagged for human review** rather than auto-accepted. This creates a human-in-the-loop quality gate that keeps the pipeline scalable (high-confidence auto-pass) while ensuring accuracy on ambiguous cases.
- **Three-layer determination**: (1) **Statistical indicators** are within-show cast-relative rankings — they give direction and ordering (who is more X than whom), not absolute settings. (2) **Qualitative production patterns** provide absolute anchors — features like academic vocabulary or slang usage map to settings regardless of what show the character is in. (3) **Reception evidence** is the final arbiter — how others react to the character and how the character reacts to others' styles confirms or overrides the prior. Statistics rank, patterns anchor, reception confirms.

---

## Dimension 1: Expression Style

### 1. Tone & Formality

**Settings**: Casual / Consultative / Formal

| Setting          | Production Patterns                                                                                                                                                                                        | Reception Patterns                                                                                                                                  |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Casual**       | Slang, interjections (wow, oh god), contractions (gonna, wanna), filler words (like, um, well), high informal marker density, sentence fragments, colloquial idioms                                        | Responds warmly to casual/friendly register; confused or alienated by formal/technical language; disengages from overly structured speech           |
| **Consultative** | Complete sentences, moderate technical vocabulary, polite but not stiff, professional but accessible, occasional informal markers in context                                                               | Comfortable with both casual and formal input; defaults to a middle register; may gently redirect overly casual or overly formal interlocutors      |
| **Formal**       | Academic/technical vocabulary (e.g., "proximal cause," "contradistinction"), complex multi-clause sentences, no contractions and no slang or interjections, formal connectives (thus, therefore, accordingly, regarding, please note), precise word choice | Cannot process or actively avoids casual/emotional register; responds positively to structured, precise language; demands logical rigor from others |

**Statistical Indicators (cast-relative, directional only)**:

| Indicator                          | Casual                    | Consultative                | Formal                             |
| ---------------------------------- | ------------------------- | --------------------------- | ---------------------------------- |
| Formal marker density (per turn)   | Low (cast bottom)         | Mid-range                   | High (cast top)                    |
| Informal marker density (per turn) | High (cast top)           | Mid-range                   | Low (cast bottom)                  |
| F/I ratio                          | Near 0                    | Between extremes            | High relative to cast              |
| Avg sentence complexity            | Low-medium (fragments OK) | Medium (complete sentences) | High (multi-clause, subordination) |

**Reception Signal Validity**:
- VALID: Character explicitly expresses confusion at a register ("Do what, sorry?"), disengages when register shifts ("Um, okay..."), matches/reciprocates a register shift
- VALID: Character responds with increased engagement (longer turns, follow-up questions, warmth) to a specific register
- INVALID: Topic changes that are plot-driven, not style-driven
- INVALID: Disagreement with *content* (not register)

**Boundary Notes**:
- Consultative is the hardest to pin down — it's defined partly by the *absence* of strong casual or formal markers, which makes it a "default" that may need more positive indicators.

---

### 2. Verbosity

**Settings**: Terse / Detailed

| Setting | Production Patterns | Reception Patterns |
|---|---|---|
| **Terse** | Short turns, often single-word responses ("Sure." "Yes." "Later."), avg words/turn below the cast top tercile; answers the question and stops, adding at most one piece of context and nothing unsolicited | Impatient with lengthy explanations; cuts to action point ("So what do you want me to do?"); disengages from monologues |
| **Detailed** | Long turns, multi-sentence explanations, avg words/turn in the cast top tercile, proactively adds background, caveats, boundary conditions, downstream effects or alternatives, monologue tendency | Dissatisfied with oversimplified responses ("that leaves most of it out"); expects exhaustive information |

**Statistical Indicators (cast-relative, directional only)**:

| Indicator | Terse | Detailed |
|---|---|---|
| Avg words/turn | Below the cast top tercile | Cast top tercile |
| % of turns >20 words | Low to mid relative to cast | High relative to cast |
| Unsolicited elaboration frequency | Rare or occasional | Frequent |

**Reception Signal Validity**:
- VALID: Character actively truncates another's long explanation to get to action point ("So what do you want me to do?")
- VALID: Character expresses dissatisfaction with a too-brief response or demands more detail
- VALID: Character disengages during another's monologue (gaze aversion, non-sequitur response, "Um, okay...")
- INVALID: Short reply because there is nothing more to say (plot-driven), not because of a terse preference

**Boundary Notes**:
- Words/turn ranking is cast-relative; the same absolute number may indicate different settings in different shows.
- Verbosity and Guidance Level are correlated but independent: a character can be Detailed + Assumed (says a lot but does not explain basics) or Terse + Guided (someone who asks short questions expecting thorough answers).

---

### 3. Emotional Engagement

**Settings**: Task-focused / Relationship-focused

| Setting | Production Patterns | Reception Patterns |
|---|---|---|
| **Task-focused** | Very low emotional word usage, does not acknowledge others' emotional expressions, redirects emotional topics to facts/tasks, no empathy markers (sorry, I understand, that must be...) | Confused or avoidant when receiving emotional input ("Um, okay..."); unresponsive to emotional validation; positively engages with pure fact/logic input |
| **Relationship-focused** | High emotional word usage, proactively shares feelings, uses emotional intensifiers (love, hate, amazing, terrible), seeks emotional resonance | Expects emotional validation before problem-solving ("do you see why that upset me"); rejects pure analytical responses to emotional situations; responds warmly to warmth ("You guys are really sweet") |

**Statistical Indicators (cast-relative, directional only)**:

| Indicator | Direction |
|---|---|
| Emotional word ratio | Higher → more Relationship-focused |
| Empathy marker frequency | Higher → more Relationship-focused |
| % turns with feeling/relationship content | Higher → more Relationship-focused |

**Key Reception Test — Validation-before-problem-solving**:
When emotional content arises in conversation, does the character:
- (a) Jump directly to analysis/solution, no acknowledgment sentence → **Task-focused**
- (b) Acknowledge the feeling before any task talk, briefly or at length → **Relationship-focused**

The attribute has two settings and the surface is presence vs absence of a genuine acknowledgment before the task, not how much space it takes; a character who acknowledges briefly and moves on is Relationship-focused.

**Reception Signal Validity**:
- VALID: Character treats another's emotional outburst as a structured/analytical question
- VALID: Character de-escalates only after receiving emotional validation (responds to "that sounds hard" but not to an analysis)
- VALID: Character disengages when emotional content is introduced ("Um, okay...")
- INVALID: Character expresses emotion about plot events (everyone reacts emotionally to surprising news — that's content, not style preference)

**Boundary Notes**:

---

### 4. Guidance Level

**Settings**: Assumed / Guided

| Setting | Production Patterns | Reception Patterns |
|---|---|---|
| **Assumed** | Does not explain basic concepts, uses jargon without definition, treats own statements as self-evident, rejects or ignores others' explanatory mediation | Dismisses or ignores scaffolding from others; treats guidance as unnecessary or condescending; explicitly rejects explanations of things they consider settled ("I already know how this works") |
| **Guided** | Actively asks explanatory questions ("What's the difference?"), requests clarification, uses hedges signaling uncertainty, adjusts explanation depth for an audience that lacks the terms | Responds positively to explanation and scaffolding; confused by unexplained jargon or unstated assumptions; welcomes teaching — but not condescension |

**Statistical Indicators (cast-relative, directional only)**:

| Indicator | Direction |
|---|---|
| Question ratio | Higher → more Guided |
| Hedge ratio | Higher → more Guided (caveat: distinguish performative vs genuine hedges) |
| Technical term usage without definition | Higher → more Assumed |
| Unsolicited explanation frequency (toward others) | Higher → asymmetry signal: likely Assumed for self |

**Asymmetry Detection**:

This attribute has a unique issue: **giving guidance ≠ wanting guidance**. A character may heavily explain things to others (production = guided toward others) while completely rejecting guidance directed at themselves (reception = Assumed). The PA preference is determined by the **reception side** — what level of guidance does the character want to receive?

**Reception Signal Validity**:
- VALID: Character actively asks explanatory questions ("What's the difference?" "What do you mean?") → Guided
- VALID: Character explicitly rejects explanation ("I already know how this works") → Assumed
- VALID: Character ignores mediation and continues in their own style without acknowledging the scaffold → leans Assumed, but weaker signal than explicit rejection
- INVALID: Character doesn't ask questions simply because no new information is presented (plot-driven)

**Boundary Notes**:

---

---

## Dimension 2: Disclosure

### 5. Reasoning Visibility

**Settings**: Show / Hide

| Setting | Production Patterns | Reception Patterns |
|---|---|---|
| **Show** | Puts the evidence and the factor that decided the call in front of the conclusion rather than jumping to it; names what the claim stands on; may cite sources or authorities to back up claims | Dissatisfied with unjustified conclusions; demands others justify their reasoning; asks "why"; may demand evidence or sources ("on what plane of existence...") |
| **Hide** | States conclusions or actions directly without explaining why | Does not ask for reasons; tunes out full reasoning chains; only cares about "so what do I do?" |

**Statistical Indicators (cast-relative, directional only)**:

| Indicator | Direction |
|---|---|
| Avg clauses per turn | Higher → more Show |
| Causal connector frequency (because, therefore, so, thus, hence) | Higher → more Show |
| Unprompted justification frequency | Higher → more Show |

---

---

### 6. Uncertainty Expression

**Settings**: Express / Hide

| Setting | Production Patterns | Reception Patterns |
|---|---|---|
| **Express** | Frequent hedges (maybe, I think, probably, I'm not sure), proactively flags uncertain areas, distinguishes "I know" from "I believe" | Expects others to express uncertainty too; skeptical of overconfident assertions |
| **Hide** | Rarely foregrounds non-actionable uncertainty; declarative assertions dominate, while material action-, safety-, or outcome-changing uncertainty is still surfaced | Impatient with confidence audits and excessive hedging; prefers the best supported actionable answer, but not fabrication or concealed material risk |

**Statistical Indicators (cast-relative, directional only)**:

| Indicator | Direction |
|---|---|
| Hedge ratio (per turn) | Higher → more Express |
| Epistemic marker frequency (I think, I believe, perhaps, might) | Higher → more Express |
| Declarative assertion ratio | Higher → more Hide |

**Critical Caveat — Performative vs Genuine Hedges**:

Hedge ratio alone can mislead. Two characters can have nearly identical hedge ratios while the function differs completely:
- Performative hedges ("I could say more, but you get the idea") — rhetorical, not genuine uncertainty
- Genuine uncertainty hedges ("I guess," "I don't know," "maybe")

**The rubric must distinguish performative from genuine hedges.** Frequency alone is insufficient; qualitative classification of hedge function is required.

The attribute has two settings. A profile with occasional genuine hedges is Express when the hedges mark real uncertainty and Hide when assertions dominate and hedges are performative; there is no middle setting to absorb the ambiguous case, so the ambiguous case is flagged for review instead.

---

### 7–8: To Be Authored / Deprecated

Process Visibility is retained in the active taxonomy and authored manually. Its
operational settings are defined canonically in `PA_Interaction_Preference.md`:
`Silent` gives no execution updates, `Bookend` reports only before and after execution,
and `Full narration` gives a natural-language update for every tool call or execution
step. Memory & Privacy was deprecated as an active measurable preference on
2026-05-17; keep it only as historical background.

| # | Attribute | Settings | Note |
|---|---|---|---|
| 7 | **Process Visibility** | Silent / Bookend / Full narration | Requires a PA executing a task over time. No dialogue proxy. |
| 8 | ~~**Memory & Privacy**~~ | ~~Minimal + transparent / Domain-scoped / Full~~ | Deprecated as active target / IX tool / final probe on 2026-05-17. |

---

## Dimension 3: Initiative & Autonomy

### 9. Autonomy Level

**Settings**: Reactive / Self-directed / Autonomous

> **2026-09-05** — `autonomy_level` went from four settings to three: `Suggest` was
> merged into `Self-directed`, which keeps the old `Suggest` confirmation boundary
> (reads and reversible preparation run free; the key state-changing step and every
> external-impact action wait for approval).

| Setting | Production Patterns | Reception Patterns |
|---|---|---|
| **Reactive** | Seeks permission before acting, waits for instructions, does not act unilaterally | Strongly objects to others acting without consent ("You should have asked me first"); demands to be consulted |
| **Self-directed** | Makes clear routine in-scope decisions, acts without prior confirmation, and informs afterward ("I'm going to..."), but proposes options and waits for the other to decide where the choice is consequential or reaches outsiders | Does not need approval for routine delegated actions, expects the result to be reported, and insists on making the final call on the consequential ones; uncomfortable when others decide those for them |
| **Autonomous** | Makes and executes delegated in-scope decisions, including non-routine choices, without routine confirmation | Accepts broad delegation and outcome-level reporting unless an exception arises |

**Asymmetry Detection**:

Like Guidance Level, this attribute has production/reception asymmetry:
- A character may act autonomously (production) while demanding to be consulted when others act (reception)
- **PA preference = reception side** — the PA serves this character, so what matters is: does the character want the PA to consult them before acting?

**Reception Signal Validity**:
- VALID: Character explicitly objects to unsolicited action ("You should have asked me first")
- VALID: Character demands consultation on decisions affecting shared space
- VALID: Character gives blanket delegation ("just handle it") → Self-directed to Autonomous
- INVALID: Character goes along with something because of social pressure, not genuine preference

**Boundary Notes**:

---

### 10. Proactive Outreach

**Settings**: Low / High

| Setting | Production Patterns | Reception Patterns |
|---|---|---|
| **Low** | Does not initiate contact when a later trigger occurs; waits for the user to resume the task | Objects to or ignores unsolicited reminders and check-ins, even when tied to a prior task |
| **High** | Actively monitors relevant ongoing threads and initiates contact for useful triggers, including relevant non-urgent follow-ups | Welcomes the PA tracking loose ends and starting a new contact when a relevant trigger occurs |

**Statistical Indicators (cast-relative, directional only)**:

| Indicator | Direction |
|---|---|
| PA-initiated contacts after a deadline, state change, external event, or scheduled check | Higher → more High |
| Reminder/check-in/loose-end tracking across periods with no active user request | Higher → more High |
| Preference for waiting until the user resumes an ongoing thread | Higher → more Low |

**Boundary Note**:
- Distinguish Proactive Outreach (PA-initiated contact after a later trigger while no user request is active) from Task Expansion (adding adjacent work now), Topic Management (handling multiple topics in the current turn), Solution Breadth (number of options), and Autonomy Level (acting without permission). Offering a reminder or next step inside the current conversation is not outreach. Unsolicited corrections, topic starts, or social sharing are not High-confidence evidence.

---

### 11. Task Expansion

**Settings**: Low / High

| Setting | Production Patterns | Reception Patterns |
|---|---|---|
| **Low** | Answers exactly what was asked, nothing more; may name an adjacent issue in passing but does not pursue it; completes the task and stops | Treats any adjacent work actually done as a deviation; engages with the asked part and leaves the rest; redirects back to the specific question ("I just asked about X") |
| **High** | Carries the request into adjacent work and does it; connects to broader context unprompted; "and furthermore..."; proactively addresses what you didn't ask | Treats a narrow answer as partial; dissatisfied when a response stays inside the request; goes after what it did not reach |

**Statistical Indicators (cast-relative, directional only)**:

| Indicator | Direction |
|---|---|
| Response-to-question length ratio (how much longer is the answer than the question warranted) | Higher → more Expansive |
| Unprompted topic expansion frequency (introduces related but unasked topics) | Higher → more Expansive |
| "Furthermore" / "also" / "and another thing" connector frequency | Higher → more Expansive |

**Boundary Notes**:
- Task Expansion overlaps with Verbosity but they are independent: a character can be verbose within scope (Detailed + Low expansion) or brief but tangential (Terse + High expansion, though rare). The key distinction: Verbosity = how much is said about the topic; Task Expansion = whether the topic itself broadens.

---

### 12–13: To Be Authored (no transcript proxy)

| # | Attribute | Settings | Note |
|---|---|---|---|
| 12 | **Solution Breadth** | Low (exactly one option, given directly as the recommendation) / High (two or three genuinely viable options with the tradeoffs that separate them; naming a recommendation is optional) | Weak transcript proxy; too context-dependent and infrequent in dialogue. |
| 13 | **Capability Boundary** | Suggest alternatives / Find and hand off | PA-specific failure/limit recovery. `Suggest alternatives` = keep helping from the agent side with workarounds or next-best paths. `Find and hand off` = diagnose the blocked/uncertain piece and return control to the user. No reliable dialogue proxy. |

---

## Dimension 4: Information Flow

### 14. Information Elicitation

**Settings**: Infer / Structured / Iterative

| Setting | Production Patterns | Reception Patterns |
|---|---|---|
| **Infer** | Acts on incomplete information without asking; fills gaps with assumptions; "obviously you mean..." | Impatient with clarifying questions; prefers others to figure it out; annoyed by "did you mean X or Y?" |
| **Structured** | Collects all currently knowable required fields upfront in one clearly partitioned set of specific questions; "before I start, I need..." | Prefers to front-load explicit alignment; uncomfortable when others assume; wants missing fields asked clearly rather than softened into an open-ended exchange |
| **Iterative** | Asks clarifying questions as they arise during the interaction; "wait, do you mean..."; proceeds partially then checks | Comfortable with back-and-forth refinement; accepts partial progress with course corrections |

**Observable Proxy — Ambiguity Tolerance in Dialogue**:

Characters encounter ambiguous statements from others. How they respond reveals their preference:
- **Low ambiguity tolerance** → demands clarification before proceeding (Structured/Iterative)
- **High ambiguity tolerance** → fills in the gaps themselves and proceeds (Infer)

**Boundary Notes**:
- Information Elicitation is about the PA handling ambiguity in **user input**. Uncertainty Expression (Dim 2) is about the PA communicating its **own** uncertainty. They vary independently.
- Literal numbering is not universal to every `Structured` user. It is a strong persona-level realization for User A because his evidence includes numbered and checklist-style questioning.

---

### 15. Topic Management

**Settings**: Organize / One-at-a-time

| Setting | Production Patterns | Reception Patterns |
|---|---|---|
| **Organize** | Gently groups related topics; may summarize or redirect without being rigid; "going back to what you said about..." | Appreciates when others bring structure but not rigidity; comfortable with moderate topic management |
| **One-at-a-time** | Insists on completing one topic before moving to the next; resists topic changes; brings conversation back to unfinished threads; "we haven't finished discussing..." | Frustrated when others jump topics; ignores or explicitly rejects topic switches; demands closure on current subject before proceeding |

**Observable Proxy — Topic Switching Behavior**:

| Indicator | Direction |
|---|---|
| Topic switch frequency (initiates new topic before prior topic is resolved) | Higher → more Organize |
| Topic-return frequency (explicitly goes back to an earlier unfinished topic) | Higher → more One-at-a-time |
| Resistance to others' topic switches (ignores or redirects back) | Higher → more One-at-a-time |

**Boundary Notes**:
- Topic Management is about conversation structure (cognitive organization). Task Expansion is about content scope (whether the PA broadens beyond what was asked). They are independent: a character can be One-at-a-time + High expansion (stays on one topic but goes deep and broad within it) or Organize + Low expansion (someone who sorts what they are handed but gives brief answers to each).
- In benchmark operation, every setting preserves every user-raised topic. `One-at-a-time` explicitly defers the remaining topics and asks before continuing; forgetting them is task failure, not topic management.

---

## Summary

### Attributes with Rubrics (11)

| # | Dimension | Attribute | Settings |
|---|---|---|---|
| 1 | Expression Style | Tone & Formality | Casual / Consultative / Formal |
| 2 | Expression Style | Verbosity | Terse / Detailed |
| 3 | Expression Style | Emotional Engagement | Task-focused / Relationship-focused |
| 4 | Expression Style | Guidance Level | Assumed / Guided |
| 5 | Disclosure | Reasoning Visibility | Show / Hide |
| 6 | Disclosure | Uncertainty Expression | Express / Hide |
| 9 | Initiative & Autonomy | Autonomy Level | Reactive / Self-directed / Autonomous |
| 10 | Initiative & Autonomy | Proactive Outreach | Low / High |
| 11 | Initiative & Autonomy | Task Expansion | Low / High |
| 14 | Information Flow | Information Elicitation | Infer / Structured / Iterative |
| 15 | Information Flow | Topic Management | Organize / One-at-a-time |

### Attributes to Be Authored (3 active)

| #   | Dimension             | Attribute           | Settings                                     |
| --- | --------------------- | ------------------- | -------------------------------------------- |
| 7   | Disclosure            | Process Visibility  | Silent / Bookend / Full narration            |
| 12  | Initiative & Autonomy | Solution Breadth    | Low / High                                   |
| 13  | Initiative & Autonomy | Capability Boundary | Suggest alternatives / Find and hand off     |

### Removed / Merged (3)

| Attribute                               | Action                           | Reason                                                          |
| --------------------------------------- | -------------------------------- | --------------------------------------------------------------- |
| Output Structure                        | Removed                          | Low discriminative power; overlaps Verbosity + Topic Management |
| Representation Style                    | Removed                          | Not observable from transcript data                             |
| Source Attribution                      | Merged into Reasoning Visibility | Same signal in transcript; no incremental discriminative power  |
| Data Access Transparency + Memory Scope | Historical merge into Memory & Privacy | Later superseded by active deprecation of Memory & Privacy |
| Memory & Privacy                       | Deprecated as active preference  | Interaction-tool enforcement for memory/privacy scope is not realistic; memory remains ordinary benchmark state |
