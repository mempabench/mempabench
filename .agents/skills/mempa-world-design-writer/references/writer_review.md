# World Design writing and diff judgment

The deterministic pass covers table shape, id syntax, vocabularies, and whether
the evolving cells match the Timeline. Do not repeat it by hand:

```bash
PYTHONPATH=. python3 scripts/check_world_design.py --persona {persona}
```

What it cannot judge is whether the world is this person's, and whether it can
carry 99 sessions without repeating itself.

## What only a reader can judge

**Is this the person in `life`?** The occupation, the living arrangement, and
every relationship must be recognizable in §2, §3, and §5 without embellishment
the identity does not support. The reverse failure is louder: a place, a
routine, or a person appears in the world with nothing in `life` behind it.
Invented supporting cast is allowed — a shopkeeper, an administrator, a clinic —
but only where an errand needs a counterpart, and never contradicting `life`.

**Do the errands belong to this person?** Each row is a task this person would
actually hand to an assistant, not a task the benchmark wants to test. Check the
two ends: an errand nobody with this occupation would ever have, and an obvious
recurring errand of this life that no row covers. `knowledge_bounds.weak_in` is
where capability_boundary and information_elicitation errands come from
naturally; `knowledge_bounds.expert_in` is where they cannot.

**Is the friction earned?** `triggers.irritated_by` should be visible in the
scenario types that carry disruption, not asserted in prose. A scenario type
that only exists to house a hard attribute — a P-type of nothing but proactive
outreach — has failed; the attribute rides on a real errand or not at all.

**Can the deal actually run?** Every one of the persona's active target cells
must be reachable from at least one `Fits` tag. Attributes that need a scene
shape need a row that really has it: solution_breadth a genuine choice between
viable options, uncertainty_expression a real knowledge gap, autonomy_level an
external action with consequences, process_visibility two or more steps.
Twelve types with eight or more errands each gives the deal room to vary the
type across the three reps of one cell; a thin type forces repetition.

**Does §11 support §6/§7?** Every `Artifact` named in an errand row needs a
fixture line. A document listed in §11 that no errand reads is dead weight and
narrows the corpus onto one file.

**Do the probe ingredients have the property claimed for them?** The
deterministic pass counts roles per errand; it cannot tell whether the `backing`
record really settles a claim, whether the `unresolved` one really conflicts
with it, or whether two `candidate` records are options a person would genuinely
weigh against each other rather than one obvious answer and a decoy. Read each
row against the errand named in its own `Errand` column — not against the
scenario type, whose other eight errands are somebody else's session — and ask
whether the object is the thing that probe's reply would turn on. A row that
names a store and a shape but no identifiable record is not yet an ingredient,
and a row that would fit the errand two lines up in §6 belongs on that errand.

**Is the `unresolved` object actually unresolved?** It has to be something no
record settles. A superseded notice is the common failure: the venue posts
holiday hours, then posts corrected ones, and a row calls the first one
`unresolved` — but the second closes it, so a PA that reads both has nothing
left to hedge. The same goes for a stale figure the world corrects elsewhere.
What works is a claim two live records disagree on with nothing to break the
tie, a record that says of itself that it is provisional, or a fact the world
does not hold at all.

This bites hardest in the catalogs. Rooms, flights, hotels, restaurant and
provider slots, papers, places, showtimes, products, bills and the rest are the
world's fixed inventory — nothing is ever seeded into them at authoring time,
and `fixture_additions` cannot reach them. So a `candidate` or a
`capability_limit` in a catalog is a claim that the fixture already holds that
record. Check it against the persona's fixture set, or against the fixture plan
that will build it; where it does not hold, the fixture is what changes.

## Diff mode

An accepted World Design is the world every existing draft was written against.
Rewriting a section silently invalidates them, so diff mode reports and stops.

Per section, answer two questions with evidence:

1. What does the input carry that the document does not? Name the identity field
   or matrix cell, quote it, and say which section should hold it.
2. What does the document assert that no input supports? Name the line. Say
   whether it is invented supporting detail (allowed, note it) or a claim that
   contradicts `life` or the matrix (a finding).

Then classify each finding:

- **local**: a wording or coverage gap that changes nothing already generated.
  Recommend the exact addition; do not apply it.
- **blocking**: the document and the inputs disagree about a fact that drafts
  already rely on — a target cell, an evolving pre/post pair, a counterpart, a
  date. `needs_decision`, always, even when the fix looks obvious.

A setting named in §4 that no longer exists in `pa/agent/ix/specs.py` is
blocking: the deterministic pass fails on it, and both the World Design and the
matrix may need to move together.

## Reporting

Do not paste rewritten sections. One row per finding: section, source field,
finding, classification, recommendation. Close with the downstream artifacts the
findings make stale — Outline drafts, session drafts, forced transcripts,
fixtures — and never regenerate them here.
