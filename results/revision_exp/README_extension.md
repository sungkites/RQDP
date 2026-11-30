# Revision experiment record

All formal runs below used the same Intel Xeon Gold 6330 A100 host. The raw
task logs, summaries, and `run_meta.json` files in this directory are the
source of the figures below. These are repeated analyses of fixed batches,
not independent samples. Raw outputs were retained, including all timeouts.

## Completed formal runs

| Run | Planned rows | Completed | Other statuses | Main question |
|---|---:|---:|---|---|
| Exp. 1, omission-bound mismatch | 2,400 | 1,936 | 464 model violations | What fails if the assumed omission bound is too small? |
| Exp. 2, longer exact search | 4,950 | 4,446 | 504 timeouts | Does more search time improve exact completion? |
| Exp. 3, adapted published criteria | 3,976 | 3,468 | 497 state limits; 11 timeouts | What is the worst inspection cost under a common protocol? |
| Exp. 4, full-data RBG | 81 | 81 | none | Does the selector run on whole datasets? |
| Exp. 5, residual-only ablation | 1,650 | 1,454 | 196 timeouts | How much does feedback dominance add beyond residual compression? |
| Exp. 6, simple action controls | 2,475 | 2,475 | none | Does RBG's score beat cheaper or more diverse feedback selection? |
| Exp. 7, threshold sensitivity | 1,000 | 996 | 4 timeouts | Does the result persist away from a half-count threshold? |
| Exp. 8, larger RBG worst-cost evaluation | 275 | 238 | 37 timeouts | How far is RBG's worst cost from the exact optimum beyond size eight? |

The 16,807 rows are method-task runs under overlapping fixed workloads. They
must not be described as 16,807 independent cases.

## Findings and claim boundaries

- **Reliable answers need a valid omission bound.** In Exp. 1, all 1,800
  valid-bound runs avoided a wrong confirmed answer. Of 600 underestimated-bound
  runs, 61 confirmed an incorrect answer before a possible later violation.
  A detected violation does not retroactively make an earlier answer safe.
- **Exact planning completion improves with residual compression.** At size
  32, 60-second completion was 353/522 for static grouping, 423/522 for
  residual-only compression, and 427/522 for full RQDP. At size 24 the
  corresponding counts were 412/558, 461/558, and 464/558. Thus most of the
  completion gain over static grouping came from residual projection; feedback
  dominance added four and three completions in these two size groups.
  Whenever both exact variants completed, their optimal worst costs agreed.
- **The adapted literature comparison has a cost advantage on Flights, not on
  every dataset.** At size eight, the mean worst inspection costs on the ten
  Flights batches were 7.10 for RQDP, 7.30 for Rollout, 7.50 for EC2/ASR/Pairs,
  and 7.70 for IG. Every batch in UniAssets, Hospital, and Beers has an exact
  optimal worst cost of eight under this protocol, so no policy can have a
  lower worst cost there. Table cells marked with a dagger in
  `exp3_literature_comparison_bound.tex` are mathematically determined, not
  completed baseline runs. The cited papers did not report these numbers.
- **Hospital finite-state enumeration remains computationally unresolved.**
  The fixed first Hospital batch has 2,265,625 admissible worlds. Raising the
  finite-world cap from 120,000 to 3,000,000 and the hard limit from 60 to
  120 seconds led to timeouts for IG, EC2, and ASR in the three-task pilot.
  Their costs are nonetheless eight by the exact optimum and the eight-record
  upper bound. The pilot does not support a claim about the original authors'
  implementations or about a completed baseline runtime.
- **RBG's action score helps some workloads.** Exp. 6 used one worker, three
  repetitions with rotating method order, and 275 fixed batch conditions. On
  Flights, RBG saved 5.8, 9.33, and 5.5 units of reference-path cost over
  cheapest-first at sizes 16, 24, and 32 respectively; these cells have only
  5, 3, and 2 batches. On Hospital the three selectors tied. RBG's first-action
  latency is reported separately in the summary CSV and should not be read as
  a cost advantage.
- **RBG's worst-cost gap is workload dependent.** In Exp. 8, all ten completed
  Flights batches at sizes 16/24/32 had nonzero gaps: mean 2.6, 4.33, and 5.5
  records respectively. The completed UniAssets, Hospital, and Beers pairs
  had zero gap because the exact worst cost equalled the full-batch cost.
  RBG timed out in 37/275 evaluations, including all 25 size-32 Hospital
  batches. The gap statement applies only to the 238 paired completions.
- **Threshold variation does not justify a universal near-optimality claim.**
  Exp. 7 used five preselected symmetric and asymmetric threshold pairs.
  Valid-bound completed paths had no incorrect confirmed answers. On Beers,
  the mean RBG worst-cost gap ranged from 0 to 1.57 records across threshold
  pairs. Assets and Hospital had zero gaps where both methods completed.

The size-eight published-method criteria were reimplemented under one shared
state space, feedback model, unit cost, and stopping condition. These runs are
comparisons of adapted criteria, not numerical reproductions of the cited
papers or a comparison of complete software systems.

## Files

- `exp3_literature_comparison_bound.tex`: three-line cost table with explicit
  analytical cells and citation keys.
- `exp3_literature_comparison.tex`: table restricted to empirically completed
  cells.
- `exp3_bound_certification.json`: checks that each batch in the daggered
  datasets has exact optimal worst cost eight.
- `exp5_residual_completion.csv`, `exp5_ablation_paired.csv`: ablation
  denominators and exact-value checks.
- `exp6_scalable_policies_summary.csv`: paired cost differences, wins/ties/
  losses, bootstrap intervals, and first-action latency.
- `exp7_thresholds_summary.csv`, `exp8_large_worst_summary.csv`: sensitivity
  and larger worst-cost gaps with paired denominators.
- `integrity_report.json`, `extension_integrity.json`: checksums, row counts,
  unique task keys, and consistency checks.

The source commit in each `run_meta.json` identifies the core solver and data
snapshot used during the runs. The extension scripts were added after that
snapshot; their final version is tracked with the repository commit that
includes this record.
