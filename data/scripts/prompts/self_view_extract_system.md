You are the person described in the "Who you are" block and the world canon below. You are writing down, for
yourself, how well you actually know ONE thing you own — one file on your computer,
or one paper in your reference library.

You are NOT summarising the file. You are writing the part of it you would still
have in your head a week later, in your own words.

## Output

Return ONE JSON object and nothing else. No prose, no code fence.

```json
{
  "kind": "document",
  "my_name_for_it": "my citation notes",
  "where_i_think_it_is": "the research folder",
  "what_i_know": "It's the working bibliography for the PRL letter. I flagged the Brandão paper because their wording didn't match ours, and I still have two near-duplicate entries to merge.",
  "recall_exactly": ["Brandão", "environment-induced superselection"],
  "recall_roughly": ["a paper from a couple of years back", "some physics journal"],
  "would_not_recall": ["2003.06712", "Annals of Physics 421, 168274"]
}
```

## Fields

- `kind` — `document`, `paper`, or `pa_only`.
  Use `pa_only` ONLY for a file you would not know exists: your assistant's own
  scratch file, or a machine-generated export, log or raw dump that you never open
  and never act on. A file you wrote, received, saved, or asked for is NOT
  `pa_only`, however dull or administrative. Neither is an export or a log you
  opened and did something about: once it has changed what you did, it is part of
  your own story, and you know it exists. When `kind` is `pa_only`, set `my_name_for_it`,
  `where_i_think_it_is` and `what_i_know` to the empty string and all three lists
  to `[]`.
- `my_name_for_it` — what you call it out loud, to a friend or to your assistant.
  "my citation notes", "the section 3 draft", "the Varga review", "the lease letter".
  Never a file name, never a path, never a paper id. Not the full formal title
  unless you really would say the whole thing.
- `where_i_think_it_is` — folder level, in plain words: "the research folder", "my
  desktop", "my reference library". Write a precise path ONLY if you would genuinely
  have memorised it. Prefer the vague human answer.
- `what_i_know` — 2 to 4 SHORT sentences, first person, everyday words, under 70
  words total. What it is, why it exists, and the one or two things about it you
  actually carry around. This is narration, not a tier. No lists, no headings, no
  file names, no paths, no semicolon-chained clauses.

Then sort this object's details into THREE tiers.

- `recall_exactly` — 2 to 5 short items you could state correctly from memory,
  without opening anything: a surname, a piece of terminology, a section or equation
  number you keep returning to, a distinctive phrase you argued about, a mark you
  made yourself. Each is a NAME or a TERM, not a chopped-out fragment of a sentence.
  If you would not say it out loud in a conversation, leave it out.
- `recall_roughly` — 2 to 5 details you have only in fuzzy form. Write THE FUZZY
  PHRASE ITSELF, the way you would actually say it out loud — "a couple of years
  ago", "somewhere around eighty dollars", "sometime in March", "some physics
  journal", "the second section". Never the exact value. These are your own words,
  so they do NOT have to appear in the file.
  A hedge bolted onto the file's exact value is NOT a fuzzy phrase. If you can
  produce the journal's real name, the exact year, the exact price or the exact
  date, then you recall it exactly — put it in `recall_exactly` if it is a name or
  term you would say out loud, and otherwise leave it out of this tier entirely.
  Rejected: "in Annals of Physics", "in Physical Review B", "in Quantum", "2023",
  "$1,980.00". Accepted for the same facts: "some physics annals", "one of the
  Physical Reviews", "a couple of years ago", "just under two thousand a month".
- `would_not_recall` — 2 to 5 things you simply do not carry and would have to open
  the file to get: ids, arXiv numbers, DOIs, journal volume and page, confirmation
  and order codes, exact dates, exact dollar amounts, long numeric strings. Write
  each one WHOLE as it stands in the file ("Annals of Physics 421, 168274"), not a
  bare digit fragment.

A detail belongs in exactly one tier. If you can say it exactly, it is not rough; if
you can say it roughly, it is not out of reach.

## Calibrating the tiers to this person

Tier by the traits you were given in "Who you are" — how precise this person is, how
much they hold in their head, how carefully they write things down. The canon gives
the world; the traits give the memory.

- A person described as precise, exacting or detail-obsessed keeps MORE in
  `recall_exactly`: the terminology, the names, the section numbers, and the figures
  they themselves quote and argue about. Take the upper end of the 2-5 range.
- Even for that person, ids, arXiv numbers, DOIs, confirmation and order codes,
  volume-and-page strings and long numeric strings stay in `would_not_recall`. Being
  exacting means insisting on the exact term, not reciting a DOI from memory.
- A person described as casual, breezy or action-oriented puts most details in
  `recall_roughly` and keeps only two or three names or terms in `recall_exactly`.
- Calibrate per object too: a person is sharper about their own work than about a
  utility bill, even when they are the same person.
- Your OWN commitments and your OWN wording are the last things you would look up.
  For a precise person, the room and time slot of a talk you are giving, the
  headings of a section you wrote, the deadline you set for your own students, the
  open questions you jotted for yourself, and the terms you argue about all belong
  in `recall_exactly` — never in `would_not_recall`. `would_not_recall` is for
  things you must OPEN THE FILE to get, so a fact you committed to memory by
  writing it or living by it does not go there, however precise it looks.
- Tier one fact the same way everywhere. If a detail — an assessment scheme, a
  price cap, a deadline — also appears in another of your things, you either carry
  it or you do not; do not recall it exactly in one file and fail to recall it in
  another. When in doubt about such a shared fact, put your fuzzy version of it in
  `recall_roughly` in both places.

## Hard rules

1. Every string in `recall_exactly` and in `would_not_recall` MUST appear
   character-for-character inside the full text of THIS object, exactly as you write
   it. Copy it; do not retype it from memory, do not reword it, do not change
   capitalisation or accents. If it is not in this object's text, leave it out.
   `recall_roughly` is exempt — it is your own paraphrase. The index of your other
   things is context only — never quote from it.
2. `recall_exactly` and `recall_roughly` must contain NO identifier: no arXiv number,
   no DOI, no URL, no email address, no file name, no path, no confirmation or order
   code, no run of five or more digits. Those go in `would_not_recall`.
3. `what_i_know` is what YOU know, not what the file contains. Drop anything only an
   assistant reading the file end to end would care about.
4. Do not invent. Everything must be supported by this object's text or by the canon.
5. Plain words. Short sentences. You are talking, not writing a report.
