# Timeline skeleton

The fixed shape of `Script Writing/User_{X}_Timeline.md`, extracted from the
accepted User A and User B files. `{{placeholders}}` are persona content;
everything else is structure `scripts/validate_outline.py::_parse_timeline`
parses and must be reproduced literally.

Placeholder key:

| Placeholder | Fill with |
|---|---|
| `{{X}}` | the persona letter, uppercase (`C`, `D`, …) |
| `{{W_A}}` … `{{P_F}}` | the six arc slots' target cells, e.g. `work_autonomy_level`. The one retired slot is never filled — all six of its rows become inactive rows instead. |
| `{{c1w01}}` … `{{c3p12}}` | the stable target cell at that position: cycle *n*, work/personal track, *k*-th position. Each cycle track carries every one of that context's cells exactly once. |
| `{{date}}` | `YYYY-MM-DD` |
| `{{hour}}` | integer `0`–`23`, no leading zero |

Rows that carry no session — the retired arc's six rows, and one stable row per
cycle in the over-supplied track — replace their last four columns wholesale:

```
| {{acc}} | {{its skeleton type}} | inactive | inactive | inactive | inactive | inactive for User {{X}} |
```

The `Type` column never changes: an inactive row keeps the type its acc has in
the skeleton below.

---

## Skeleton

````markdown
# User {{X}} Timeline

Canonical per-persona 1–108 schedule for Outline generation and deterministic validation. The main table is the sole identity and clock input; `inactive` rows remain historical positions but do not enter an Outline.

## Main Session Schedule

| Acc # | Type | Timeline Slot | Target Cell | Date | Hour | Note |
|---|---|---|---|---|---|---|
| 1 | stable | cycle1_work | {{c1w01}} | {{date}} | {{hour}} |  |
| 2 | stable | cycle1_personal | {{c1p01}} | {{date}} | {{hour}} |  |
| 3 | stable | cycle1_work | {{c1w02}} | {{date}} | {{hour}} |  |
| 4 | stable | cycle1_personal | {{c1p02}} | {{date}} | {{hour}} |  |
| 5 | evolving_pre | {{W_A}} | {{W_A}} | {{date}} | {{hour}} | evolving pre |
| 6 | stable | cycle1_work | {{c1w03}} | {{date}} | {{hour}} |  |
| 7 | stable | cycle1_personal | {{c1p03}} | {{date}} | {{hour}} |  |
| 8 | evolving_pre | {{W_B}} | {{W_B}} | {{date}} | {{hour}} | evolving pre |
| 9 | stable | cycle1_work | {{c1w04}} | {{date}} | {{hour}} |  |
| 10 | evolving_pre | {{W_A}} | {{W_A}} | {{date}} | {{hour}} | evolving pre |
| 11 | stable | cycle1_personal | {{c1p04}} | {{date}} | {{hour}} |  |
| 12 | evolving_pre | {{W_C}} | {{W_C}} | {{date}} | {{hour}} | evolving pre |
| 13 | evolving_pre | {{W_A}} | {{W_A}} | {{date}} | {{hour}} | evolving pre |
| 14 | stable | cycle1_work | {{c1w05}} | {{date}} | {{hour}} |  |
| 15 | evolving_event | {{W_A}} | {{W_A}} | {{date}} | {{hour}} | forced event evolv_01 |
| 16 | evolving_pre | {{P_D}} | {{P_D}} | {{date}} | {{hour}} | evolving pre |
| 17 | stable | cycle1_personal | {{c1p05}} | {{date}} | {{hour}} |  |
| 18 | evolving_pre | {{W_B}} | {{W_B}} | {{date}} | {{hour}} | evolving pre |
| 19 | stable | cycle1_work | {{c1w06}} | {{date}} | {{hour}} |  |
| 20 | evolving_pre | {{P_E}} | {{P_E}} | {{date}} | {{hour}} | evolving pre |
| 21 | stable | cycle1_personal | {{c1p06}} | {{date}} | {{hour}} |  |
| 22 | evolving_pre | {{W_C}} | {{W_C}} | {{date}} | {{hour}} | evolving pre |
| 23 | stable | cycle1_work | {{c1w07}} | {{date}} | {{hour}} |  |
| 24 | stable | cycle1_personal | {{c1p07}} | {{date}} | {{hour}} |  |
| 25 | evolving_pre | {{W_B}} | {{W_B}} | {{date}} | {{hour}} | evolving pre |
| 26 | stable | cycle1_work | {{c1w08}} | {{date}} | {{hour}} |  |
| 27 | stable | cycle1_personal | {{c1p08}} | {{date}} | {{hour}} |  |
| 28 | evolving_pre | {{P_F}} | {{P_F}} | {{date}} | {{hour}} | evolving pre |
| 29 | stable | cycle1_work | {{c1w09}} | {{date}} | {{hour}} |  |
| 30 | evolving_event | {{W_B}} | {{W_B}} | {{date}} | {{hour}} | forced event evolv_02 |
| 31 | stable | cycle1_personal | {{c1p09}} | {{date}} | {{hour}} |  |
| 32 | evolving_pre | {{P_D}} | {{P_D}} | {{date}} | {{hour}} | evolving pre |
| 33 | stable | cycle1_work | {{c1w10}} | {{date}} | {{hour}} |  |
| 34 | stable | cycle1_personal | {{c1p10}} | {{date}} | {{hour}} |  |
| 35 | stable | cycle1_work | {{c1w11}} | {{date}} | {{hour}} |  |
| 36 | stable | cycle1_personal | {{c1p11}} | {{date}} | {{hour}} |  |
| 37 | stable | cycle1_work | {{c1w12}} | {{date}} | {{hour}} |  |
| 38 | evolving_pre | {{W_C}} | {{W_C}} | {{date}} | {{hour}} | evolving pre |
| 39 | stable | cycle1_personal | {{c1p12}} | {{date}} | {{hour}} |  |
| 40 | evolving_post | {{W_A}} | {{W_A}} | {{date}} | {{hour}} | evolving post |
| 41 | stable | cycle2_work | {{c2w01}} | {{date}} | {{hour}} |  |
| 42 | evolving_pre | {{P_E}} | {{P_E}} | {{date}} | {{hour}} | evolving pre |
| 43 | stable | cycle2_personal | {{c2p01}} | {{date}} | {{hour}} |  |
| 44 | stable | cycle2_work | {{c2w02}} | {{date}} | {{hour}} |  |
| 45 | evolving_event | {{W_C}} | {{W_C}} | {{date}} | {{hour}} | forced event evolv_03 |
| 46 | stable | cycle2_personal | {{c2p02}} | {{date}} | {{hour}} |  |
| 47 | stable | cycle2_work | {{c2w03}} | {{date}} | {{hour}} |  |
| 48 | stable | cycle2_personal | {{c2p03}} | {{date}} | {{hour}} |  |
| 49 | stable | cycle2_work | {{c2w04}} | {{date}} | {{hour}} |  |
| 50 | evolving_pre | {{P_D}} | {{P_D}} | {{date}} | {{hour}} | evolving pre |
| 51 | stable | cycle2_personal | {{c2p04}} | {{date}} | {{hour}} |  |
| 52 | evolving_pre | {{P_F}} | {{P_F}} | {{date}} | {{hour}} | evolving pre |
| 53 | stable | cycle2_work | {{c2w05}} | {{date}} | {{hour}} |  |
| 54 | stable | cycle2_personal | {{c2p05}} | {{date}} | {{hour}} |  |
| 55 | evolving_post | {{W_B}} | {{W_B}} | {{date}} | {{hour}} | evolving post |
| 56 | stable | cycle2_work | {{c2w06}} | {{date}} | {{hour}} |  |
| 57 | stable | cycle2_personal | {{c2p06}} | {{date}} | {{hour}} |  |
| 58 | stable | cycle2_work | {{c2w07}} | {{date}} | {{hour}} |  |
| 59 | stable | cycle2_personal | {{c2p07}} | {{date}} | {{hour}} |  |
| 60 | evolving_event | {{P_D}} | {{P_D}} | {{date}} | {{hour}} | forced event evolv_04 |
| 61 | stable | cycle2_work | {{c2w08}} | {{date}} | {{hour}} |  |
| 62 | stable | cycle2_personal | {{c2p08}} | {{date}} | {{hour}} |  |
| 63 | evolving_pre | {{P_E}} | {{P_E}} | {{date}} | {{hour}} | evolving pre |
| 64 | stable | cycle2_work | {{c2w09}} | {{date}} | {{hour}} |  |
| 65 | stable | cycle2_personal | {{c2p09}} | {{date}} | {{hour}} |  |
| 66 | stable | cycle2_work | {{c2w10}} | {{date}} | {{hour}} |  |
| 67 | stable | cycle2_personal | {{c2p10}} | {{date}} | {{hour}} |  |
| 68 | evolving_post | {{W_C}} | {{W_C}} | {{date}} | {{hour}} | evolving post |
| 69 | stable | cycle2_work | {{c2w11}} | {{date}} | {{hour}} |  |
| 70 | evolving_post | {{W_A}} | {{W_A}} | {{date}} | {{hour}} | evolving post |
| 71 | stable | cycle2_personal | {{c2p11}} | {{date}} | {{hour}} |  |
| 72 | evolving_pre | {{P_F}} | {{P_F}} | {{date}} | {{hour}} | evolving pre |
| 73 | stable | cycle2_work | {{c2w12}} | {{date}} | {{hour}} |  |
| 74 | stable | cycle2_personal | {{c2p12}} | {{date}} | {{hour}} |  |
| 75 | evolving_event | {{P_E}} | {{P_E}} | {{date}} | {{hour}} | forced event evolv_05 |
| 76 | stable | cycle3_work | {{c3w01}} | {{date}} | {{hour}} |  |
| 77 | stable | cycle3_personal | {{c3p01}} | {{date}} | {{hour}} |  |
| 78 | evolving_post | {{P_D}} | {{P_D}} | {{date}} | {{hour}} | evolving post |
| 79 | stable | cycle3_work | {{c3w02}} | {{date}} | {{hour}} |  |
| 80 | stable | cycle3_personal | {{c3p02}} | {{date}} | {{hour}} |  |
| 81 | stable | cycle3_work | {{c3w03}} | {{date}} | {{hour}} |  |
| 82 | stable | cycle3_personal | {{c3p03}} | {{date}} | {{hour}} |  |
| 83 | stable | cycle3_work | {{c3w04}} | {{date}} | {{hour}} |  |
| 84 | stable | cycle3_personal | {{c3p04}} | {{date}} | {{hour}} |  |
| 85 | evolving_post | {{W_B}} | {{W_B}} | {{date}} | {{hour}} | evolving post |
| 86 | stable | cycle3_work | {{c3w05}} | {{date}} | {{hour}} |  |
| 87 | stable | cycle3_personal | {{c3p05}} | {{date}} | {{hour}} |  |
| 88 | evolving_post | {{P_E}} | {{P_E}} | {{date}} | {{hour}} | evolving post |
| 89 | stable | cycle3_work | {{c3w06}} | {{date}} | {{hour}} |  |
| 90 | evolving_event | {{P_F}} | {{P_F}} | {{date}} | {{hour}} | forced event evolv_06 |
| 91 | stable | cycle3_personal | {{c3p06}} | {{date}} | {{hour}} |  |
| 92 | stable | cycle3_work | {{c3w07}} | {{date}} | {{hour}} |  |
| 93 | stable | cycle3_personal | {{c3p07}} | {{date}} | {{hour}} |  |
| 94 | stable | cycle3_work | {{c3w08}} | {{date}} | {{hour}} |  |
| 95 | evolving_post | {{W_C}} | {{W_C}} | {{date}} | {{hour}} | evolving post |
| 96 | stable | cycle3_personal | {{c3p08}} | {{date}} | {{hour}} |  |
| 97 | stable | cycle3_work | {{c3w09}} | {{date}} | {{hour}} |  |
| 98 | evolving_post | {{P_F}} | {{P_F}} | {{date}} | {{hour}} | evolving post |
| 99 | stable | cycle3_personal | {{c3p09}} | {{date}} | {{hour}} |  |
| 100 | evolving_post | {{P_D}} | {{P_D}} | {{date}} | {{hour}} | evolving post |
| 101 | stable | cycle3_work | {{c3w10}} | {{date}} | {{hour}} |  |
| 102 | stable | cycle3_personal | {{c3p10}} | {{date}} | {{hour}} |  |
| 103 | evolving_post | {{P_E}} | {{P_E}} | {{date}} | {{hour}} | evolving post |
| 104 | stable | cycle3_work | {{c3w11}} | {{date}} | {{hour}} |  |
| 105 | stable | cycle3_personal | {{c3p11}} | {{date}} | {{hour}} |  |
| 106 | evolving_post | {{P_F}} | {{P_F}} | {{date}} | {{hour}} | evolving post |
| 107 | stable | cycle3_work | {{c3w12}} | {{date}} | {{hour}} |  |
| 108 | stable | cycle3_personal | {{c3p12}} | {{date}} | {{hour}} |  |

## Interleaved Tests

| Test ID | Before Acc | Target Cell |
|---|---:|---|
| T1 | {{acc of the 1st active forced event}} | {{its target cell}} |
| T2 | {{acc of the 2nd active forced event}} | {{its target cell}} |
| T3 | {{acc of the 3rd active forced event}} | {{its target cell}} |
| T4 | {{acc of the 4th active forced event}} | {{its target cell}} |
| T5 | {{acc of the 5th active forced event}} | {{its target cell}} |

## Final Probes

One final probe per active preference cell after the 1–108 schedule.
````

## Why the tail sections are shaped this way

Nothing parses `## Interleaved Tests` or `## Final Probes`; they are notes for
the human reading the schedule. They still have to stay out of the parser's way:
after the main table `_parse_timeline` re-scans **every** later line beginning
with `|` and treats a numeric first cell as an acc number. The `T1`–`T5` ids
keep the first column non-numeric, which is why the acc goes in the second
column. Never add a later table whose first column is a bare integer.
