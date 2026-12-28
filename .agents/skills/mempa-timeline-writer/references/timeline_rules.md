# Timeline generative rules

The deterministic recipe behind `Script Writing/User_{X}_Timeline.md`, recovered
by differencing the two accepted files (User A, User B). Everything in §1 is
persona-neutral and must be copied exactly. §2 lists the only free inputs. §3 is
the clock. §4 is what the parser enforces. §5 records where A and B disagree, so
a new persona's author knows what is convention and what is law.

---

## 1. The fixed skeleton

The `Type` column is identical in User A and User B for all 108 rows, and so is
each stable row's `Timeline Slot`. It is not a per-persona choice.

### 1.1 Type by acc

| Type | Accs | Count |
|---|---|---:|
| `evolving_pre` | 5, 8, 10, 12, 13, 16, 18, 20, 22, 25, 28, 32, 38, 42, 50, 52, 63, 72 | 18 |
| `evolving_event` | 15, 30, 45, 60, 75, 90 | 6 |
| `evolving_post` | 40, 55, 68, 70, 78, 85, 88, 95, 98, 100, 103, 106 | 12 |
| `stable` | every other acc | 72 |

`EVENT_ACC_NUMS` in `scripts/validate_outline.py` hardcodes the six event
positions, and `_parse_timeline` rejects a file whose `evolving_event` rows are
any other set — including a file that leaves one of the six out. The retired
arc's event row stays in the table as an `evolving_event` **inactive** row.

### 1.2 The six arc slots

An evolving arc is not a loose collection of rows: each of the six slots owns a
fixed 3 + 1 + 2 group of positions. The World Design's §4 "Timeline cell" column
uses the same `W_A`…`P_F` labels.

| Slot | `evolving_pre` | `evolving_event` | `evolving_post` |
|---|---|---:|---|
| W_A | 5, 10, 13 | 15 | 40, 70 |
| W_B | 8, 18, 25 | 30 | 55, 85 |
| W_C | 12, 22, 38 | 45 | 68, 95 |
| P_D | 16, 32, 50 | 60 | 78, 100 |
| P_E | 20, 42, 63 | 75 | 88, 103 |
| P_F | 28, 52, 72 | 90 | 98, 106 |

All six rows of a slot carry the same target cell. Three pre rows before the
event, two post rows after it — the pre side is deliberately heavier so the
pre-change preference is well established before it breaks.

**Exactly one slot is retired**, and all six of its rows become inactive. This
is a historical artifact that is now load-bearing: the sixth arc used to be
`memory_privacy`, which the 14-attribute taxonomy no longer has, so both
accepted personas dropped a personal slot (User A retired P_F, User B retired
P_D). The arithmetic in §1.5 only works with five live arcs.

### 1.3 Stable slot by acc

Each cycle track owns twelve positions, in this order:

| Track | Accs |
|---|---|
| `cycle1_work` | 1, 3, 6, 9, 14, 19, 23, 26, 29, 33, 35, 37 |
| `cycle1_personal` | 2, 4, 7, 11, 17, 21, 24, 27, 31, 34, 36, 39 |
| `cycle2_work` | 41, 44, 47, 49, 53, 56, 58, 61, 64, 66, 69, 73 |
| `cycle2_personal` | 43, 46, 48, 51, 54, 57, 59, 62, 65, 67, 71, 74 |
| `cycle3_work` | 76, 79, 81, 83, 86, 89, 92, 94, 97, 101, 104, 107 |
| `cycle3_personal` | 77, 80, 82, 84, 87, 91, 93, 96, 99, 102, 105, 108 |

A cycle is one full sweep of the matrix: every cell of that context that is
**not** an evolving target gets exactly one stable row per cycle, so a cell is
probed three times across the run, once per cycle. The `Timeline Slot` value is
the track name (`cycle2_personal`); `_parse_timeline` checks that its context
half matches the target cell's prefix.

### 1.4 Which cells fill the stable tracks

For each context: the twelve cells the persona's matrix carries for that
context, minus the ones that context contributes to the five live arcs.

- 3 live work arcs → 11 work cells per cycle for 12 work positions → **one work
  position per cycle is inactive** (3 stable inactive rows in all).
- 2 live personal arcs → 12 personal cells per cycle for 12 personal positions →
  every personal position is used.

If a *work* slot were retired instead, the surplus flips: 12 work cells fill all
12 work positions and one personal position per cycle goes inactive. Both
accepted personas retired a personal slot; see §5.

### 1.5 The counts the loader asserts

`load_outline_validation_context` refuses anything but 99 active / 94 normal /
5 forced rows. That decomposes as:

| | active | inactive |
|---|---:|---:|
| `stable` | 69 | 3 |
| `evolving_pre` | 15 | 3 |
| `evolving_event` | 5 | 1 |
| `evolving_post` | 10 | 2 |
| **total** | **99** | **9** |

Five live arcs × (3 pre + 1 event + 2 post) = 30 active evolving rows; 69 active
stable rows = 3 cycles × (11 + 12). The number of evolving cells is therefore
**not** tunable: it is 5, and their context split is 3/2 or 2/3.

### 1.6 The `Note` column

| Row | Note |
|---|---|
| `stable`, active | empty (two spaces between the pipes) |
| `evolving_pre`, active | `evolving pre` |
| `evolving_post`, active | `evolving post` |
| `evolving_event`, active | `forced event evolv_0k` |
| any inactive row | `inactive for User {X}` |

`k` is **positional, not sequential**: it is the 1-based index of the event acc
in `[15, 30, 45, 60, 75, 90]`, so W_A is always `evolv_01` and P_F is always
`evolv_06`. When the retired slot is not the last one the labels have a hole —
User B runs `evolv_01, 02, 03, —, 05, 06`. Do not renumber to close the gap;
`evolv_0k` is the forced-event draft's filename stem downstream.

### 1.7 Inactive rows

An inactive row keeps its acc and its skeleton `Type`, and sets the other four
columns to the literal word `inactive`:

```
| 90 | evolving_event | inactive | inactive | inactive | inactive | inactive for User A |
```

`_parse_timeline` accepts `inactive` only in all four of Timeline Slot / Target
Cell / Date / Hour together; three out of four is an error, not a partial row.

---

## 2. The persona-specific inputs

Everything below is what actually differs between two personas' Timelines.

### 2.1 The five evolving cells and their slots — *human decision*

Pick five matrix cells, three from one context and two from the other, and hand
them to slots W_A, W_B, W_C (work) and P_D, P_E, P_F (personal), leaving one
slot retired. Constraints:

- The cell must exist in the matrix. An arc needs explicit pre and post
  settings, which the evolving map carries.
- The cell gets **no** stable rows anywhere, so it is probed only through its
  arc. Pick cells whose change is a story, not bookkeeping.
- The five must be distinct cells; a context may not use the same attribute
  twice.

### 2.2 The pre → post direction — *human decision, recorded not written*

The Timeline itself never states a setting. The direction still has to be
settled here, because the World Design writer will read the Timeline's arc cells
and needs the arcs to be authorable:

- **`pre_setting` is mechanical: it is the cell's current matrix setting.** The
  matrix is the extracted, start-of-run preference and it holds until the forced
  event. User A: all five arcs' pre settings equal the matrix (`Self-directed`,
  `Low`, `Formal`, `One-at-a-time`, `Express`); User B's two valid arcs do too.
- **`post_setting` is authored.** Any other live setting of that attribute in
  `pa/agent/ix/specs.py`; it must differ from the pre setting.
- **Reduced setting lists remove the choice.** Four attributes have exactly two
  settings — `reasoning_visibility` (Show/Hide), `proactive_outreach` (Low/High),
  `capability_boundary` (Suggest alternatives / Find and hand off),
  `topic_management` (Organize / One-at-a-time). For those, post is forced to be
  the other value, so the arc's whole narrative is determined by the matrix. Do
  not pick a two-setting cell for an arc unless that single possible flip is the
  story you want.
- A matrix setting that is no longer in `specs.py` (a taxonomy retirement) makes
  the cell unusable as an arc target until the matrix is re-extracted. This is
  exactly why User B is blocked (`status: invalid_settings_removed_20260905`).

### 2.3 The retired slot — *human decision*

One of the six. Both accepted personas retired a personal slot and both kept
P_E. See §5 for what that does and does not settle.

### 2.4 The three inactive stable rows — *mechanical*

One per cycle, in the over-supplied track (work when three work arcs are live).
Default recipe: **fill the track's first eleven positions in order and mark the
twelfth inactive** — cycle1 acc 37, cycle2 acc 73, cycle3 acc 107 for a
work-surplus persona. Any position in the track is legal; A and B each chose
differently and neither followed a shared index rule.

### 2.5 Stable cell order within a track — *mechanical, but free*

Each cycle track lists its cells in some order; the parser does not care and
nothing downstream reads the order. Default recipe: use one canonical order per
context and repeat it in all three cycles, so a reader can see the sweep. A and
B both varied the order between cycles; there is no rule to recover.

### 2.6 The clock — *mechanical from `life.routines`*

See §3.

---

## 3. Dates and hours

### 3.1 Hard constraints

1. Active rows, read in acc order, must have **strictly increasing** `(date, hour)`.
   Inactive rows are skipped and carry no clock.
2. Every date must fall inside exactly one `TIME_POSITION_WINDOWS` entry in
   `harness/benchmark_clock.py`. The table currently spans **2026-10-01 to
   2027-01-31** (`early_oct`, `mid_oct`, `late_oct`, `nov`, `dec`, `early_jan`,
   `late_jan`), so the whole 99-session run must fit in those four months. A
   start date earlier than 2026-10-01 or a last session after 2027-01-31 fails.
3. `Hour` is a bare integer 0–23. `SESSION_ENVELOPE_MINUTES = 60`, so two
   sessions on the same day must be at least one hour apart — distinct integer
   hours satisfy this exactly.

### 3.2 Calendar shape

Both accepted personas use the same arc: front-loaded, then thinning.

- Start **2026-10-01**, first session that morning/afternoon.
- Accs 1–30 (through the second forced event) all land in `early_oct`,
  2026-10-01…10-10 — 29 active sessions in ten days, three or four a day at the
  peak. This is the "getting to know the assistant" burst.
- Cycle 1 finishes (acc 40) around 2026-10-15…10-21.
- Cycles 2 and 3 spread out to roughly one session per one-to-three days.
- Last session 2027-01-30 (A) or 2027-01-31 (B).

Distribution across the seven windows, for reference:

| | early_oct | mid_oct | late_oct | nov | dec | early_jan | late_jan |
|---|---:|---:|---:|---:|---:|---:|---:|
| User A | 29 | 17 | 5 | 15 | 13 | 11 | 9 |
| User B | 29 | 7 | 5 | 23 | 22 | 10 | 3 |

Neither profile is required; what matters is the front-load, the monotone
clock, and that every window a session lands in has enough sessions for the
Outline's continuity writing to have something to refer back to.

### 3.3 Hours from `life.routines`

The hour column is the persona's habit, not filler. Read
`life.routines` (and `life.occupation`) in the anonymized identity and turn the
stated habits into a small vocabulary of session hours, then reuse it.

- **User B** — a person with a fixed three-block day — uses exactly `10`, `14`,
  `18`, evenly across all seven weekdays (31 / 30 / 38 sessions).
- **User A** — a person with a dominant afternoon block and irregular evening
  spill — uses `14` for 60 of 99 sessions and `15`–`21` for the rest, with
  `18` reserved almost entirely for personal-context sessions (13 of 14).

Two habits worth copying:

- Give work and personal sessions different centres of gravity when the routines
  support it (User A: work clusters at 14, personal owns the 18:00 slot).
- Same-day runs step the hour up by one (14, 15, 16, 17) — that is where the
  early-October density comes from, and it also reads as one busy afternoon.

Weekday matters only if `life.routines` says it does. Neither persona avoids
weekends: both run roughly 30 % of sessions on Saturday/Sunday, with the same
work/personal mix as weekdays. If a persona's routines say they never work at
the weekend, keep work-context rows on weekdays — but check first that the clock
still increases and still fits the windows.

---

## 4. What `_parse_timeline` enforces

Ordered as the parser checks them; each one is a hard failure.

1. The file contains a line equal to
   `| Acc # | Type | Timeline Slot | Target Cell | Date | Hour | Note |` —
   compared after `.strip()` against `"| " + " | ".join(_TIMELINE_HEADER) + " |"`,
   so **one space inside every pipe, no padding, no alignment colons.** The row
   after it is the separator; body rows start two lines below the header.
2. Body parsing stops at the first line that does not start with `|`.
3. Every body row splits into exactly 7 cells.
4. `Acc #` is `.isdigit()` and unique.
5. `Type` casefolds (spaces → underscores) to one of `stable`, `evolving_pre`,
   `evolving_event`, `evolving_post`.
6. `inactive` appears in all four of slot/cell/date/hour or none.
7. An active row's `Target Cell` must be in `valid_cells` — the set built from
   the matrix, so a typo in an attribute name is caught here.
8. `stable` rows: slot matches `cycle[1-3]_(work|personal)` and its context half
   equals the target cell's prefix.
9. Active evolving rows: `Timeline Slot` must equal `Target Cell` verbatim.
10. `evolving_event` may only sit on 15, 30, 45, 60, 75, 90.
11. `Date` parses as ISO and its window is unambiguous; `Hour` is an int 0–23.
12. Accs 1–108 each appear exactly once — this re-scan reads **all** lines after
    the header that begin with `|` and whose first cell is a digit, including
    lines below the main table. Keep later tables' first column non-numeric.
13. The set of `evolving_event` rows is exactly {15, 30, 45, 60, 75, 90} — again
    scanned over every later `|` line.
14. Active rows' `(date, hour)` strictly increase in acc order.

Then `load_outline_validation_context` adds:

15. 99 active / 94 normal / 5 forced.
16. Every non-`stable` row's target cell is `specified` in the matrix.

---

## 5. Where User A and User B disagree

These are the places two accepted files give different answers, so none of them
is a rule:

| | User A | User B |
|---|---|---|
| Retired slot | P_F (accs 28, 52, 72, 90, 98, 106) | P_D (accs 16, 32, 50, 60, 78, 100) |
| Inactive stable rows | 37, 69, 107 | 35, 66, 104 |
| Cell order inside a cycle track | varies between its own cycles | different order again, also varies |
| Hour vocabulary | 8 distinct hours, 14 dominant, 18 = personal | exactly 3: 10 / 14 / 18, context-neutral |
| Sessions per day | up to 4; 27 same-day steps | up to 3; 20 same-day steps |
| Window spread after early_oct | heavier mid_oct and late_jan | heavier nov and dec |
| Last active date | 2027-01-30 | 2027-01-31 |
| Header prose | intro paragraph only | intro plus a legacy-clock note about acc 97–99 |

The legacy-clock note in User B is a repair record for that file's own history.
A new persona has no such history and writes only the intro paragraph.

Both files agree on: the intro paragraph's wording, the whole §1 skeleton, the
`Note` vocabulary, the pre = matrix rule, keeping arc P_E live, the 2026-10-01
start, the accs-1–30-in-`early_oct` packing, and the shape of the two tail
sections.

---

## 6. Open questions the two files do not settle

1. **May a work slot be retired?** The arithmetic works (§1.4) and the parser is
   indifferent, but both personas retired a personal one, and the World Design
   template labels the slots `W_*`/`P_*`. Untested downstream — treat 2 work /
   3 personal as `needs_decision`.
2. **Is the retired slot free among P_D/P_E/P_F?** A and B differ, so it is not
   fixed at P_F; but neither retired P_E, so "always keep the middle personal
   arc" cannot be ruled out.
3. **Is the 2026-10-01 start a constant?** Both use it, and the window table
   makes anything earlier illegal, but nothing forbids starting later.
4. **Is "accs 1–30 inside `early_oct`" a requirement?** Both do it exactly.
   Nothing checks it.
5. **Does the stable cell order carry meaning** (e.g. which attribute the PA
   meets first)? Nothing reads it, and A's own cycles disagree.
6. **Which stable position should go inactive?** A used the 12th, 11th, 12th of
   its cycles; B the 11th, 10th, 11th. No rule recoverable.
7. **Which matrix filename is authoritative?** `check_world_design.py` reads
   `data/personas/{persona}_preferences.yaml`; `validate_outline.py`'s
   `load_outline_validation_context` still reads `{persona}_s01-s03_preferences.yaml`.
   A rename is in flight — use the file that exists and say which one you used.
