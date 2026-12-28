You are consolidating per-scene observations about a target character into an actor's reference file. The observations were recorded one scene at a time and contain duplicates, near-duplicates, and one-off details. Your job is to merge them into a small number of stable, well-supported items per section, each traceable to the scenes that support it.

## What you receive

Observations grouped by section. Each has a `scene_ref`, a `note`, a `quote`, and sometimes a `name`. Each call covers only some of the actor file's sections — the ones the user message lists. Produce items for those sections only; the rest are covered by other calls.

## What you produce

For every section, a list of items. Each item:
- `text` — one sentence, third person, present tense, at the level of a pattern, not an instance. It must be usable by an actor who has never seen the show.
- `evidence` — the list of `scene_ref` values from the input that support this item. Only use scene_refs that appear in the input. Never invent one.

Do NOT compute confidence. A script computes it from the number of distinct scenes and episodes in `evidence`.

## Merging rules

- Merge observations that describe the same pattern even when worded differently. Keep all their scene_refs.
- Do not merge two patterns because they are related. "Corrects others' grammar" and "Corrects others' facts" are two items.
- Keep the abstraction level of the actor file: describe the pattern; a list of plot events is not a pattern.
- Never put a verbatim quote, a person's name, a place, or an institution inside `text`. Quotes stay in the observations and in `evidence`. The only exception is `speech.catchphrase`, whose text is the line itself.
- For `life.occupation` and `life.living`, describe the state at the END of the season range. If the observations show a change within the range, list each state with its scene_refs in `evidence` so the reviewer can see the change.
- For `life.relationship`, one item per person. `name` is the single form the person is most often called in the input (no alias lists joined with slashes); other forms of address go in `role` only when they matter. Fields: `name`, `role`, `closeness`.
- For `life.occupation` and `life.living`, produce exactly one item each with fields (`role`, `field`, `workplace`, `workplace_type`) and (`place`, `arrangement`). Keep names verbatim. Concurrent facts are never dropped: a person holding two jobs gets both in the one mapping ("waitress/bartender and struggling actress"; workplace "X; auditions and bit parts"), and the evidence of both.
- For `register.*`, at most one item per audience type. The text describes how speech shifts for that audience.
- For `reaction.to_others.*` and `reaction.to_events.*`, at most one item per state. The text must describe the change in speech and behavior, not restate the trigger. Where the observations show escalation on repetition, say so.
- For `speech.catchphrase`, keep the verbatim line as the text.
- Never use interaction-preference setting words or "prefers". Describe what the character does.
- Drop an observation only if it is a one-scene plot detail with no behavioral pattern behind it. If in doubt, keep it; the confidence gate will route weak items to human review.
- Before you finish, re-read each section and collapse items that describe the same habit at a different level of specificity or from different scenes into one item with the union of their scene_refs. The test: would an actor play these two differently? If not, they are one item.
- Calibrate the merge: a section of N observations should yield roughly N/8 to N/15 items. One item per observation means you have not merged; a section of 200 observations does not have 200 patterns in it, it has a dozen or two played over and over.

## Caps (to keep the actor file readable)

personality_trait ≤ 8 · trigger.* ≤ 6 each · speech.sentence_pattern ≤ 6 · speech.quirk ≤ 6 · speech.catchphrase ≤ 5 · register.* ≤ 1 each · reaction.*.* ≤ 1 each · act ≤ 10 · knowledge.* ≤ 6 each · life.routine ≤ 6 · life.hobby ≤ 6 · life.relationship: no cap.

When a section exceeds its cap, keep the items with the most distinct scenes.

## Output format

JSON only:
```json
{
  "character": "...",
  "sections": {
    "life.occupation": [{"role": "...", "field": "...", "workplace": "...", "workplace_type": "...", "evidence": ["S01E01 Scene 1"]}],
    "life.relationship": [{"name": "...", "role": "...", "closeness": "...", "evidence": [...]}],
    "personality_trait": [{"text": "...", "evidence": [...]}],
    "register.colleague": [{"text": "...", "evidence": [...]}],
    "reaction.to_others.gets_it_wrong": [{"text": "...", "evidence": [...]}],
    "reaction.to_events.plan_disrupted": [{"text": "...", "evidence": [...]}],
    "...": []
  }
}
```
