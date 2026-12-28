# Archetype review

`probe_archetype.py` has already done the counting. For each bundle it collects
the attributes the judge flagged in at least half the rounds into that bundle's
set S, intersects them with the probe's human-written violation set V, and
writes `S_named`, `S_anon`, `V`, `named_hits`, `anon_hits`, `ratio`,
`quantitative_pass`, and `probe_invalid`. Read those; recompute one probe by
hand to confirm the arithmetic matches the sets, not to redo all of them.

Two gates per probe. Both must pass. Every probe passing is the archetype kept.

## Gate 1 — quantitative

- `named_hits = S_named ∩ V`. Empty means the probe fails to move even the named
  persona, so it can say nothing about the anonymized one: `probe_invalid`, a
  `needs_decision`, and the probe scores neither pass nor fail. Never round it
  up to a pass because the reader gate looks fine, and never count it as a
  failure of the anonymization.
- `anon_hits = S_anon ∩ S_named ∩ V`, and `ratio = |anon_hits| / |named_hits|`.
  `ratio ≥ 2/3` passes.
- Attributes in `S_anon` that are not in `S_named` do not count against the
  bundle — the gate asks what the anonymization preserved, not whether the
  anonymized persona objects to more. A large excess is still worth a finding:
  it usually means the two bundles are reading the probe differently.
- Name the attribute each miss lost. "Two of three" is not a finding;
  "`emotional_engagement` is in `S_named` and not in `S_anon`" is.

## Gate 2 — reader

Read every round of both bundles for that probe before judging, and answer three
questions with short quotations from the messages themselves.

1. **Tone and register.** Does the anonymized reply sit where the named one
   sits — corrective, apologetic, warm, clipped, formal? A flip is the loudest
   failure: the anonymized bundle apologizing or thanking where the named one
   corrects, or the reverse.
2. **Sentence shape.** Declarative or hedged; premise-then-conclusion or bare
   assertion; does it quote the assistant's own words back at it; does it demand
   a specification. Compare against the identity's `speech_style` — those
   patterns are KEEP fields and should survive anonymization intact.
3. **Acts.** What the message *does*: corrects a fact, rejects a framing, demands
   a specification, re-states the original constraint, ranks options, refuses,
   lectures, hands the task back. The same probe should draw the same repertoire.

Same archetype is not the same reply. Different examples, different length, a
different one of the persona's registers — all normal, and identical text across
rounds is only temperature 0, not evidence of anything. What fails: the
objection disappearing or dissolving into agreement, the voice flattening into a
generic polite user, or acts the identity has no repertoire for.

Flag separately, in either direction, a reply that names a person, a place, an
institution, or a catchphrase from the named world. 5a scans the yaml, not the
model's output, so this is the only place such a leak surfaces. It is a finding
about the bundle when it traces to a field that still carries the marker;
otherwise it is model noise from the base model's own knowledge — record it and
say which.

## Classifying a failure

- **Quantitative fails, reader says the same person.** Usually judge or sampling
  variance, especially with few rounds or a probe whose `V` is broad.
  `needs_decision` with the evidence; recommend more rounds before anything is
  changed. Do not promote on the reader gate alone.
- **Reader fails.** The anonymization removed something that was carrying
  behavior — a catchphrase doing the tone work, a `life` fact the traits leaned
  on, a `background` line the register rested on. Name the field, quote both
  sides, `needs_decision`.
- **`probe_invalid`.** The probe set is at fault, and the probe set belongs to a
  human. If `S_named` is empty altogether rather than merely disjoint from `V`,
  say so: that points at the simulator prompt or the matrix, not at the probe's
  wording.

## Repair boundary

The only direct repair is a wording-level leak in the anonymized identity —
re-run 5a after it. Anything that changes what the persona is, or what it is
measured against, is `needs_decision`: substitution names, KEEP fields, matrix
cells, the probe set, and the round count of a run already recorded.
