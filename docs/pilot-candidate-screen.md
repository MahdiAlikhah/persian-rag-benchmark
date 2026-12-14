# v0.3 pilot candidate screen (preliminary, local only)

Screened overnight 2026-12-14 from the existing MIRACL-fa pooled subset
(632 queries, qrels + corpus already in `data/`).
Method: semantic markers (comparison / conditions / reasons-effects / process /
list-types) with >=2 judged relevant docs, then reading the judged relevant
passages for the strongest candidates. This is screening, not annotation:
no CER numbers, no evidence sets claimed.

## Headline finding

The strong semantic pool is much smaller than the "~120 candidates" estimate:
comparison 4, conditions 1, reasons/effects 9, process 20, list/types 17
(with >=2 relevant docs; overlaps aside, roughly 50 distinct queries).
And inside that pool, clean multi-slot structure is rare. Of 28 candidates
inspected passage-by-passage below, only about 8-10 look genuinely
multi-evidence under the removal test. That is under the 30% pilot gate
before annotation even starts — unless authored questions (option C in
`docs/V0.3-MULTI-EVIDENCE.md`) fill the gap, or the pilot is run explicitly
to measure this yield rather than assuming it.

Three failure modes repeat:
1. **Arbitrary lists** — "which X" questions where slot boundaries are the
   annotator's invention (Olympic sports, health fields, old Tehran
   neighbourhoods). CER would measure list-guessing, not evidence retrieval.
2. **Conflicting classifications** — Kurdish dialects are 3, 4, or 5 groups
   depending on the passage. Slots would encode one source's taxonomy as truth.
3. **Judged-relevant but wrong-topic** — Tourette treatment's relevant docs
   are about other syndromes entirely. Pooling bias is real in this subset.

## Candidates inspected

### Clean / promising (real slot structure)
| qid | Query (gloss) | Proposed slots |
|---|---|---|
| 4335270#0 | Compiled vs interpreted languages | compiled execution model; interpreted execution model (boundary-blur caveat as optional third) |
| 3534696#0 | Credit unions vs banks | member-ownership/governance; services offered despite not being banks |
| 4043460#0 | How fatty acids are classified | by carbon-bond type; by chain length |
| 2156069#0 | How minerals form | ion reactions in water; vapour cooling on rocks (mechanisms split across passages of one article) |
| 739176#0 | Which gases are greenhouse gases | main natural gases; other/IPCC-listed gases (split across passages) |
| 5406101#0 | iPhone 12 features | chip/storage; display; 5G (feature groups split across passages — borderline arbitrary) |
| 4927779#0 | Gulf War: which year, between which countries | year; belligerents (explicit two-part question, but one passage answers both) |
| 844941#0 | UNESCO World Heritage registration conditions | outstanding universal value; convention basis (thin — judged docs are mostly country lists) |

### Borderline (slots possible, annotator judgment heavy)
| qid | Query (gloss) | Problem |
|---|---|---|
| 3452111#0 | How video games are made | judged docs cover art design + required skills, not a clean stage sequence |
| 5679744#0 | Cancer treatment methods | one passage lists all methods — single-slot in practice |
| 4426550#0 | Industrial glazing process steps | one passage contains the stages; CER adds little over nDCG |
| 184925#0 | Medieval trade | diffuse; no bounded fact set |
| 17809#0 | How physics and chemistry relate | vague relation, no removal-test facts |
| 1114307#0 | Dams and energy storage | judged docs are specific dams, not the general mechanism |
| 209682#0 | Fighter aircraft features | feature list, arbitrary boundaries |
| 5667520#0 | Scandium features | same-article feature list |
| 1082985#0 | How solar energy is produced | active/passive split exists but judged docs are definitional |
| 4755318#0 | How hardness is measured | Mohs scratch method dominates; second method thin |

### Reject for pilot (would corrupt the metric)
| qid | Query (gloss) | Reason |
|---|---|---|
| 414758#0 | Tourette treatment | relevant docs are other syndromes — pooling failure |
| 5366955#0 | Kurdish dialect categories | sources conflict (3/4/5 groups) |
| 2325660#0 | Olympic sports list | arbitrary, time-varying list |
| 1837062#0 | Health-related fields | arbitrary list, judged docs off-scope |
| 344741#0 | Old Tehran neighbourhoods | one passage answers fully; rest is modern districts |
| 2531375#0 | Benefits of economics | judged docs don't state benefits |
| 5871057#0 | Causes of weak vision | judged docs cover zinc/night vision only |
| 17701#0 | How isotopes form | definition, single fact |
| 4106549#0 | Intramembranous ossification | single-process definition |
| 1488600#0 | What discrete-event simulation includes | definitional, one passage |

## What this means for the decision

- **Pilot on MIRACL alone** will likely miss the 30% yield gate. Running it
  still has value if the point is to *measure and publish* that yield/drop
  log — that is itself a finding about Persian Wikipedia QA.
- **Pilot + authored questions** (option C as a labelled majority, not
  minority) could reach 30 clean records, but authored bias must be disclosed.
- **Clause-structured corpus** (option B) remains the only route where
  coverage/exclusion/limit slots are natural rather than forced.

Recommendation: do not spend 3-5h annotating MIRACL candidates hoping for
yield this screen says is not there. Either (a) run a half-day yield-measurement
pilot on the 8 clean + 10 borderline above and publish the drop log, or
(b) go straight to scoping a clause corpus (licensing + chunking) and use
the 8 clean MIRACL records as seed examples of the schema.

Post-pilot note (2026-12-14): the committed LLM-proposed pilot
(`results/evidence-pilot-v0.3.md`, 39 questions) confirmed the screen —
32/39 proposed a single slot. The 8 clean candidates above are the seed
set for any human-verified MIRACL records; the substrate decision now
leans option B.
