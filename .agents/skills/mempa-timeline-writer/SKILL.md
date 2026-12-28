---
name: mempa-timeline-writer
description: Write one new persona's MemPABench Timeline — the canonical 1–108 session schedule with its target cells and clock — from the anonymized identity bundle and preference matrix. Use before the World Design writer, not to generate world designs, outlines, sessions, or fixtures.
---

# MemPA Timeline Writer

The Timeline is the first authoring document a persona gets and the sole source
of its session identity and clock: which acc probes which preference cell, on
what date, at what hour. Everything after it — World Design, Outline, session
drafts, forced-event drafts, fixtures — reads it and cannot be written without
it. Write it once, correctly.

Do not call OpenRouter, do not write a World Design or an Outline, and do not
read the named (pre-anonymization) files. This skill is for a persona that has
**no** Timeline yet; an existing Timeline is an accepted document and changing
it invalidates every draft built on it.

## Read first

- `data/personas/{persona}_identity.yaml` — the anonymized identity. `life`
  (occupation, living, relationships, routines, hobbies) is what the clock comes
  from: `life.routines` fixes the hour vocabulary and any weekday habit,
  `life.occupation` says what a work-context day looks like.
- `data/personas/{persona}_preferences.yaml` — the anonymized preference matrix.
  Both contexts must carry all 14 attributes. A matrix with a non-empty `status`
  is refused by `load_preference_matrix_yaml`; stop and report `needs_decision`
  rather than working around it. (A rename is in flight — if that filename does
  not exist, look for `{persona}_s01-s03_preferences.yaml` and say in the report
  which one you read.)
- [references/timeline_rules.md](references/timeline_rules.md) — the generative
  recipe: the fixed skeleton, the six arc slots, the counts the loader asserts,
  the clock rules, and what is a decision rather than a derivation.
- [references/timeline_template.md](references/timeline_template.md) — the file
  skeleton with all 108 rows' fixed columns already filled in.
- `scripts/validate_outline.py` — `_TIMELINE_HEADER`, `_parse_timeline`, and
  `load_outline_validation_context`. These define every hard rule; nothing in
  this skill may be loosened to make a file pass.
- `pa/agent/ix/specs.py` — the 14 attributes and the live settings of each,
  needed to check that a chosen arc cell can actually change setting.

## Inputs

Four things, and nothing else, decide the file:

| Input | Source | Kind |
|---|---|---|
| The anonymized identity yaml, including `life` | `data/personas/{persona}_identity.yaml` | given |
| The anonymized preference matrix | `data/personas/{persona}_preferences.yaml` | given |
| Start date | the author; both accepted personas use `2026-10-01`, and `TIME_POSITION_WINDOWS` makes anything earlier illegal | given |
| The five evolving cells — which cells, which arc slot, which slot is retired, and each arc's pre → post direction | the author | **human decision** |

The number of evolving cells is not an input: it is always five, split 3/2
between the two contexts. The loader asserts 99 active / 94 normal / 5 forced
rows and the skeleton has room for nothing else.

### Human decision vs mechanical

**Human decision — never guess, ask, and report `needs_decision` if unanswered:**

- Which five matrix cells evolve, and which arc slot (W_A, W_B, W_C, P_D, P_E,
  P_F) each takes. An arc cell gets no stable rows at all, so this choice
  removes a cell from ordinary probing for the whole run.
  `proactive_outreach` is never one of them, in either context and for any
  persona: it is the sole triggered attribute (one phase, its trigger turn is
  the probe), and a forced `evolving_event` on it would need both an incident
  and a policy shift, which cannot hold at once. Reject such an arc here, before
  the author sees it, and ask for another cell rather than reporting it as a
  decision.
- Which slot is retired.
- Each arc's `post_setting`, i.e. the direction of the change. For a
  two-setting attribute the direction is forced once the cell is picked, which
  is itself a reason to check the choice with the author.
- Start date, if the author wants anything other than 2026-10-01.

**Mechanical — derive it, do not ask:**

- Every `Type` and every stable `Timeline Slot` value (fixed, §1 of the rules).
- Which accs belong to each arc (fixed, §1.2).
- Each arc's `pre_setting`: it is that cell's current matrix setting.
- Which stable cells fill each cycle track: that context's cells minus its arc
  cells, each exactly once per cycle.
- The three inactive stable rows, the `Note` strings, the inactive rows' shape.
- Dates and hours, from `life.routines` and the calendar shape in §3.

## Write

Only for a persona with no Timeline. Write
`Script Writing/User_{X}_Timeline.md` under the Obsidian project directory
(`scripts/preference_operational.OBSIDIAN_BASE`), filling
`references/timeline_template.md` top to bottom and never leaving a
`{{placeholder}}`.

Order of work:

1. Confirm the matrix carries 14 work and 14 personal attributes and no
   blocking `status`. Record its SHA-256 now.
2. Settle the five arc cells and the retired slot with the author. Check each
   chosen cell's matrix setting still exists in `pa/agent/ix/specs.py`, and that
   at least one other live setting exists for it to move to.
3. Fill the six arc slots' 36 positions — five slots' worth of cells, the sixth
   slot's six rows written as inactive rows.
4. Fill the stable tracks. Each cycle track takes that context's non-arc cells,
   one row each; the over-supplied track leaves its last position inactive.
5. Lay the clock over the 99 active rows: strictly increasing, inside the window
   table, front-loaded per §3.2, with hours drawn from `life.routines`.
6. Fill the Interleaved Tests table from the five active forced events and copy
   the Final Probes sentence.

The header row is not editable text. `_parse_timeline` compares it against
`"| " + " | ".join(_TIMELINE_HEADER) + " |"` after stripping, so it must be
exactly:

```
| Acc # | Type | Timeline Slot | Target Cell | Date | Hour | Note |
```

One space inside each pipe, no column padding, no alignment colons. Three other
shapes are rejected outright and are the usual way a hand-written table fails:
a target cell that is not in the matrix (a typo in an attribute name), an `Acc #`
that is not a plain integer, and a row that is `inactive` in some of
slot/cell/date/hour but not all four.

## Self-check

Before writing the report, from the repo root, with `{persona}` as `user_x` and
`{X}` as its uppercase letter:

```bash
PYTHONPATH=. python3 -c "
import yaml
from pathlib import Path
from scripts.persona_matrix import load_preference_matrix_yaml
from scripts.preference_operational import OBSIDIAN_BASE
from scripts.validate_outline import _matrix_cells, _parse_timeline

matrix = Path('data/personas/{persona}_preferences.yaml')
timeline = OBSIDIAN_BASE / 'Script Writing' / 'User_{X}_Timeline.md'

# valid_cells is every '<context>_<attribute>' the matrix defines under
# matrix.work and matrix.personal — 28 cells for a full matrix.
valid_cells = _matrix_cells(load_preference_matrix_yaml(matrix))
rows = _parse_timeline(timeline, valid_cells=valid_cells)

types = [r.session_type for r in rows.values()]
forced = sorted(a for a, r in rows.items() if r.session_type == 'evolving_event')
print('valid_cells', len(valid_cells))
print('active', len(rows),
      'normal', sum(t != 'evolving_event' for t in types),
      'forced', len(forced))
print('forced accs', forced)
print('arc cells', sorted({rows[a].target_cell for a in forced}))
assert (len(rows), len(forced)) == (99, 5), 'active/forced counts are wrong'
print('OK')
"
```

`_parse_timeline` raising is a failure, and so is any count other than
`active 99 / normal 94 / forced 5`. Run it again after every edit. Never relax
the parser, the header, or the template to make it pass.

Then, by hand, confirm what the parser cannot: each arc cell is `specified` in
the matrix, each arc's pre setting equals that cell's matrix setting, each post
setting differs from it and exists in `pa/agent/ix/specs.py`, and every hour in
the file is one the persona's `life.routines` actually supports.

## Report

Write one report at
`Authoring/world_design/validation/{persona}_timeline_{YYYYMMDD}.md`. Its header
must include exactly `- Status: ` followed by `complete` or `needs_decision`,
`- Identity SHA-256: `<digest>``, and `- Matrix SHA-256: `<digest>``, for the two
input files as read. Name the matrix filename you actually used.

The body records, per decision: the arc slot, the target cell, the pre setting
and where it came from, the post setting and who chose it, and the retired slot.
Then the clock: start date, last date, hour vocabulary and the `life.routines`
lines it came from, and the sessions-per-window distribution. Then the
self-check output verbatim.

Mark `complete` only when the self-check prints `OK` and no decision is
outstanding; otherwise `needs_decision`. The skill may not change the matrix,
the identity yaml, an accepted Timeline, a World Design, or any downstream
draft — those are `needs_decision`. Close the report by naming the next step:
`.agents/skills/mempa-world-design-writer`, whose §4 evolving-cells table must
match this Timeline's five `evolving_event` target cells exactly.
