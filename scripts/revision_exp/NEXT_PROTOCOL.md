# Additional revision experiments, fixed before formal runs

These are exploratory extensions on datasets already used to develop the
method. They are not independent confirmation.

## Experiment 5: residual-only ablation

- Claim: feedback dominance adds a measurable search benefit beyond dynamic
  residual-query compression.
- Rival explanation: the earlier gain over static grouping comes solely from
  residual-query compression.
- Comparison: `Kernel(mode="residual")` against the archived static and RQDP
  runs on exactly the same fixed V27 batches, sizes 16/24/32, omission bounds
  0/1/2, and unit/heterogeneous costs. The new run uses the same A100 host,
  60-second time limit, two-million-state limit, 4 GiB per-process memory cap,
  and 16 workers.
- Primary outcomes: completion rate at 1, 5, 15, and 60 seconds; paired
  expanded-state ratio among mutually completed tasks. Exact worst-case values
  must agree whenever both methods complete. Do not use a paired-subset mean
  as a full-workload result or treat multicore runtimes as formal millisecond
  latency.
- Falsifier: residual-only matches or exceeds RQDP completion and state
  efficiency across the intended multi-query workloads.

## Experiment 6: scalable action selection controls

- Claim: RBG's threshold-disagreement score improves on simpler selectors
  when all policies share the same allowed states, feedback, and answer test.
- Rival explanation: most of RBG's observed performance comes from the common
  stopping rule rather than its action score.
- Comparison: RBG, cheapest-first, and feedback-diversity selection. The latter
  maximizes the number of distinct next feedback states per unit inspection
  cost. These are mechanism controls, not reproductions of published systems.
  Use all fixed V27 batches at sizes 16/24/32 with `r=1`, heterogeneous costs,
  and half-count thresholds. No task is selected using observed performance.
- Primary outcome: paired reference-path inspection cost. Report per-dataset,
  per-size wins, losses, ties, mean paired differences, and batch-level
  bootstrap intervals. Report full task denominators and model violations.
- Timing: one worker, three repetitions, rotating method order. Summarize
  within-task median first-action latency, then aggregate across tasks. Timing
  and inspection-cost comparisons are separate.
- Falsifier: RBG does not reduce reference-path cost relative to the controls,
  or the gain is confined to one dataset/size cell.

For both experiments, raw JSONL includes every planned method task, status,
time, expanded states, peak RSS, and source/hardware metadata. Dry runs use a
separate directory. Formal outputs are placed in `results/revision_exp/`.

## Experiment 7: query-threshold sensitivity

- Claim: the cost and reliability conclusions are not an artifact of the
  half-count threshold used in the main tables.
- Use the fixed V27 size-eight batches from all four datasets, `r=1`, unit
  inspection costs, and five threshold pairs chosen independently of the
  reference outcomes: `(2,2)`, `(4,4)`, `(6,6)`, `(2,6)`, `(6,2)`.
- Compare RQDP exact worst-case cost with RBG policy worst-case cost and their
  reference-path costs. Check every confirmed answer against the reference.
  Report all planned task denominators, timeouts, and the paired cost gap only
  where both policies finished. The asymmetric pairs test shared-record
  queries that may settle at different times.
- A failure would be large RBG worst-case gaps or wrong certified answers
  under a valid omission bound in one or more threshold settings.

## Experiment 8: RBG worst-case gap above size eight

- Use every fixed V27 batch of sizes 16/24/32 with `r=1`, unit costs, and the
  half-count threshold. Compute the exact worst-case cost of RBG's policy in an
  isolated process with a predeclared 60-second and 4 GiB cap. Pair it with
  RQDP's existing exact values from Experiment 2 only when both completed.
- First run five fixed tasks at sizes 16 and 24: the first hash-ordered batch
  from each dataset and the second Hospital batch. If at least three of the five
  size-24 tasks hit the cap, omit size 32 as a whole and record that decision;
  otherwise run all three sizes. No individual task is selected based on its
  observed result.
- Report coverage (`paired/total`), mean and maximum worst-case cost gap on
  the paired subset, and limit rates on the full planned denominator. A small
  paired gap is only a conditional result when coverage is low.
