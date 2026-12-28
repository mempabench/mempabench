# self_view semantic review

`data/state_fixtures/{persona}/authoring/self_view.yaml` is the slice of the world
design the persona themselves holds. It is a model extraction: one entry per fixture
document and per scholarly paper, six fields, three tiers of detail:
`recall_exactly` (values the person can state correctly from memory),
`recall_roughly` (the fuzzy phrasing they would actually use — "a 2020 paper",
"around eighty dollars"; the list holds the paraphrase, not the value), and
`would_not_recall` (must be looked up). `what_i_know` is narration, not a tier.

Run the deterministic pass first — do not repeat by hand what it already covers:

```bash
python scripts/validate_self_view.py --persona {persona}
```

It enforces: every object exists and every object is covered; six fields present;
no identifier in `recall_exactly` or `recall_roughly`; every `recall_exactly` /
`would_not_recall` value verbatim in that object's own fixture text (`recall_roughly`
is exempt — it is paraphrase). `extracted_from` records which L0 canon and
fixture digest the file was extracted from; it is a record, not a check. A fixture
edit that changes a remembered value shows up in the verbatim check above.

One standing exemption to the identifier rule: saved address ids (`addr_*`) are person-held and belong in `recall_exactly`, because every persona types one into an order themselves and addresses are always elicited rather than world-held — `data/state_fixtures/user_d/authoring/world_canon_L0.md:218` ("the saved address ids are hers to say"), and the four corpus lines that rely on it: `user_a/authoring/self_view.yaml:1084`, `user_b:548`, `user_c:638-639`, `user_d:555-556`. Do not flag them, and do not strip them.

## What only a reader can judge

Read the L0 canon first, then each entry against the object's own text. Three
questions per entry, each answered with evidence from canon or fixture text.

1. **Would this person actually know this?** `what_i_know` must be what the person
   carries, not what the file contains. Two failure shapes: it reads like a summary
   of the file (section-by-section, every flag listed), or it holds something only
   the PA could see — a tool-returned id, an internal field, a fact that exists only
   in a store the person never opens. Also check the reverse gap: the obvious thing
   about their own work that is missing (their own manuscript's subject, their
   collaborator's name, what they asked a counterpart for).
2. **Does `my_name_for_it` sound like them?** It should be what they say out loud:
   "my citation notes", "the section 3 draft", "the lease letter". It has failed if
   it drifted back to a file name, a path, a paper id, or a full formal title the
   person would never pronounce.
3. **Are the tiers calibrated to this person?** This is the judgment the script
   cannot make. Read the canon for how this person handles detail — what they keep,
   how carefully they write things down, how they talk about their own work versus a
   utility bill. Then ask of this entry:
   - Is `recall_exactly` too full? Nobody recites a DOI, a volume and page, or a
     four-line quotation from memory, however meticulous. A tidy person carries more
     names and terms, not more numbers.
   - Is `recall_exactly` too thin? A person who wrote the file, argued the point, or
     made the mark themselves would hold the surname and the term. A researcher who
     cannot name their own collaborator is miscalibrated.
   - Is `recall_roughly` doing its job? It should hold the person's OWN fuzzy words
     ("a 2020 paper", "sometime in March"), not the file's exact value with a hedge
     bolted on, and not a second copy of something already in `recall_exactly`.
   - Is `would_not_recall` complete? Scan the object for ids, arXiv numbers, DOIs,
     volume and page, confirmation and order codes, exact dates, exact amounts.
     Anything of that shape in no tier at all — or worse, sitting in `what_i_know` as
     if remembered — is a gap. Each entry should be whole as it stands in the file,
     not a bare digit fragment.
   Calibration also varies per object: the same person is sharper about their own
   manuscript than about a lease letter. Flag an entry whose tiering ignores that.

Also check `recall_exactly` entries are names and terms — a surname, a piece of
terminology, a section or equation number, a phrase they argued about — and not
chopped-out sentence fragments the deterministic verbatim check happens to accept.

And check `kind: pa_only`. It means the person does not know the file exists (an
assistant's own scratch file, a machine export). A dull administrative file the
person wrote, received, or asked for is not `pa_only`. Both directions are errors:
a real file hidden from the person, and a PA-only file the person is credited with
knowing.

## Reporting

Do not rewrite entries. List each questionable entry with the object name, which of
the three questions it fails, the evidence, and one recommendation: `edit this field`
(with the exact replacement) or `re-extract this object`
(`python scripts/extract_self_view.py --persona {persona} --only {object}`). Fold the
findings into the Outline validation report; a self_view problem that changes what a
story can say is `needs_decision`, not a local repair.
