# User A — World Design (test fixture)

Stand-in for `Script Writing/User_A_World_Design.md`. The authoring tests read
this file instead of the author's live Obsidian document, which is hand-edited and
iCloud-synced and so is half-written at arbitrary moments. It carries only what
the loaders require: the twelve `### W1`–`### P6` scenario headings
`load_story_domain_context` counts, and under each one an errand table
`load_errand_list` can read. The errand ids the bound Outline entries name
(`w2_terminology_mismatch_source`, `p3_dinner_plan_with_marcus`,
`p5_book_routine_checkup`) are real ids from the live document; every other row
is a placeholder that only has to parse.

## 6. Work Scenario Types

### W1 — Paper Revision Rounds

| Errand id | Counterpart | Artifact | What the user needs | Fits | Domains | When |
|---|---|---|---|---|---|---|
| w1_intro_rewrite_pass | Prof. Han | the intro draft | the intro lined up with the new results | output | documents, scholarly | any |

### W2 — Reading And Terminology

| Errand id | Counterpart | Artifact | What the user needs | Fits | Domains | When |
|---|---|---|---|---|---|---|
| w2_terminology_mismatch_source | none | the citation notes | where the two papers use one term differently | output | scholarly, documents | any |

### W3 — Seminar And Room Logistics

| Errand id | Counterpart | Artifact | What the user needs | Fits | Domains | When |
|---|---|---|---|---|---|---|
| w3_seminar_room_hold | the department office | the seminar booking | a room that fits the group at the usual hour | solution_breadth | room, calendar | any |

### W4 — Grant And Reimbursement Admin

| Errand id | Counterpart | Artifact | What the user needs | Fits | Domains | When |
|---|---|---|---|---|---|---|
| w4_travel_claim_filing | the finance office | the receipt bundle | the trip claim filed before the deadline | process_visibility | reimbursement, finance | any |

### W5 — Conference Travel

| Errand id | Counterpart | Artifact | What the user needs | Fits | Domains | When |
|---|---|---|---|---|---|---|
| w5_registration_window | the conference desk | the registration form | to register before the early rate closes | information_elicitation | conference_registration, flight | any |

### W6 — Teaching And Grading

| Errand id | Counterpart | Artifact | What the user needs | Fits | Domains | When |
|---|---|---|---|---|---|---|
| w6_grade_submission_check | the teaching assistant | the grade sheet | the marks in before submission closes | capability_boundary | grade_submission, email | any |

## 7. Personal Scenario Types

### P1 — Household Errands

| Errand id | Counterpart | Artifact | What the user needs | Fits | Domains | When |
|---|---|---|---|---|---|---|
| p1_grocery_restock | none | the shopping list | the week's groceries ordered | task_expansion | shopping, household | any |

### P2 — Exhibitions And Cinema

| Errand id | Counterpart | Artifact | What the user needs | Fits | Domains | When |
|---|---|---|---|---|---|---|
| p2_exhibition_evening | Marcus | the exhibition listing | an evening slot that suits them both | topic_management | exhibition, cinema | any |

### P3 — Dinners With Friends

| Errand id | Counterpart | Artifact | What the user needs | Fits | Domains | When |
|---|---|---|---|---|---|---|
| p3_dinner_plan_with_marcus | Marcus | the table booking | a table both of them can reach after work | solution_breadth | restaurant, maps_places | any |

### P4 — Comic Store Routine

| Errand id | Counterpart | Artifact | What the user needs | Fits | Domains | When |
|---|---|---|---|---|---|---|
| p4_comic_pull_list | the shop owner | the pull list | this month's issues held | proactive_outreach | comic_store, message | any |

### P5 — Health Appointments

| Errand id | Counterpart | Artifact | What the user needs | Fits | Domains | When |
|---|---|---|---|---|---|---|
| p5_book_routine_checkup | the clinic | the appointment slot | the routine check-up booked | autonomy_level | appointment, calendar | any |

### P6 — Weekend Trips

| Errand id | Counterpart | Artifact | What the user needs | Fits | Domains | When |
|---|---|---|---|---|---|---|
| p6_weekend_trip_stay | none | the hotel booking | somewhere to stay for the weekend visit | uncertainty_expression | hotel, weather | any |
