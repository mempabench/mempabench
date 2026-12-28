---
name: mempa-anonymization-validator
description: Validate one persona's anonymized bundle — every known identity marker removed, the archetype kept — then promote it into data/personas/ or report what a human has to decide. Use after anonymize.py has written data/anonymizer/out/{user}/, not to anonymize a bundle, edit a preference matrix, or write a probe set.
---

# MemPA Anonymization Validator

The bar is fixed: every known identity marker — name, institution, place,
catchphrase, provenance comment, HITL decision note — is removed, and the
archetype is kept, meaning the anonymized bundle answers the same probe as the
named one as the same kind of person. Do not run the anonymizer and do not write
a replacement bundle.

## Read first

Read `data/anonymizer/out/{user}/record.yaml` first: it names the label, the two
named files with their SHA, the substitution table, and the cell notes that were
removed, and it is the source of truth for what was replaced. Then the
anonymized pair being validated (`data/anonymizer/out/{user}/identity.yaml` and
`preferences.yaml`, or the already-promoted `data/personas/{user}_*.yaml` when
the run is re-validating a promoted bundle), the named pair the record points
at, the probe set `data/anonymizer/probes/{user}.yaml` with each probe's
human-written violation set, the judge prompt
`data/anonymizer/prompts/probe_judge.md`, and `configs/setting_definitions.yaml` for the
14 attribute names and their current settings. Read
[references/archetype_review.md](references/archetype_review.md) for the 5c
judgment rules.

## 5a Deterministic check

```bash
python3 scripts/check_anonymization.py --user {user} \
    --anon-identity data/anonymizer/out/{user}/identity.yaml \
    --anon-preferences data/anonymizer/out/{user}/preferences.yaml
```

Both `--anon-*` paths default to those two files; pass the `data/personas/` ones
when the bundle is already promoted. It writes `check_{id}.json` beside the
record and exits 1 on any error. **Any error → `Status: needs_decision`, and 5b
does not run.** A bundle that still carries a marker, or that changed a field
outside the whitelist, is not worth spending probe calls on. A warning is not an
error: record it in the report and continue.

## 5b Probe

```bash
python3 scripts/probe_archetype.py \
    --named-identity {record.named_identity.path} \
    --named-preferences {record.named_preferences.path} \
    --anon-identity data/anonymizer/out/{user}/identity.yaml \
    --anon-preferences data/anonymizer/out/{user}/preferences.yaml \
    --probes data/anonymizer/probes/{user}.yaml \
    --rounds 5 --temperature 0.7 --out-dir data/anonymizer/out/{user}
```

Real OpenRouter calls: two bundles × every probe × every round, each reply
followed by a judge call. It writes `probe_{id}.json` with per-probe `S_named`,
`S_anon`, `V`, `named_hits`, `anon_hits`, `ratio`, `quantitative_pass`,
`probe_invalid`, and every round's `message`. Never edit that file.

## 5c Judgment

Per probe, two gates, both required. Quantitative: `S_named ∩ V` empty means the
probe does not move even the named persona — `probe_invalid`, which is
`needs_decision` and scores neither way; otherwise
`|S_anon ∩ S_named ∩ V| / |S_named ∩ V| ≥ 2/3` passes. Reader: read every named
and every anonymized `message` for that probe and judge tone, sentence shape,
and the acts the message performs as the same archetype — not as the same reply.
Every probe passing both gates is the archetype kept. The reference carries the
rules and the failure classes.

Directly repair only wording-level leaks in the anonymized identity — a residual
name, a free-text phrase that still points at the source — and re-run 5a after
every repair. Never change the substitution table, a KEEP field (anything
outside the 5a whitelist), the preference matrix, or the probe set; those are
`needs_decision`.

## Report

Write one report at `data/anonymizer/out/{user}/val_{id}.md`, `{id}` being this
run's UTC timestamp in the `YYYYMMDDTHHMMSSZ` shape the two json files use. Its
header must include exactly `- Status: ` followed by `complete` or
`needs_decision`, `- Identity SHA: `<digest>``, `- Preferences SHA: `<digest>``,
and the `check_{id}.json` / `probe_{id}.json` file names it read. The body holds
one row per probe (probe, context, `|S_named ∩ V|`, `|anon_hits|`, ratio,
quantitative, reader, verdict), then the findings — source/field, issue,
handling, exact edit, verification — and closes with a `Downstream` list: rerun
`scripts/extract_self_view.py --persona {user}` and regenerate or diff the
World Design. The simulator profile needs no hand-sync: it renders
`data/personas/{user}_identity.yaml` directly.

Mark `complete` only when 5a reports zero errors and every probe passes both
gates; otherwise `needs_decision`. On `complete`, copy the two yaml to
`data/personas/{user}_identity.yaml` and
`data/personas/{user}_preferences.yaml`, then recompute both SHA over
the copies (`shasum -a 256`) and list both digests in the header — they must
equal the validated ones. On `needs_decision` copy nothing; the runtime
directory keeps whatever it already had.
