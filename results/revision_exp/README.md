# Revision experiments

The four formal experiments use the frozen core-source snapshot
`5fcd5238c7869b8b34aa98a8ed60504fb480e2b4` and the predicate datasets
already in this repository. They ran on one Intel Xeon Gold 6330 server. The
original solver modules were not changed. Each raw JSONL line represents one
planned method task, including tasks that reached a limit. Run metadata are in
`exp1/` through `exp4/`.

For a fresh reproduction, set `RQDP_REVISION_RUN` to a new single directory
name (for example, `replication_01`) before invoking the scripts. Outputs then
go to `results/revision_exp/replication_01/`, leaving these formal files intact.
Run `python scripts/revision_exp/verify_outputs.py` after all four experiments.

| Experiment | Planned rows | Completed | Other outcomes | Main output |
|---|---:|---:|---|---|
| Omission-bound mismatch | 2,400 | 1,936 | 464 model violations | `exp1_r_mismatch_summary.csv` |
| Relaxed exact-search budget | 4,950 | 4,446 | 504 timeouts | `exp2_anytime_completion.csv`, `exp2_paired_rbg_gap.csv` |
| Size-eight Table 3 audit | 3,976 | 3,468 | 497 finite-state limits, 11 timeouts | `exp3_table3_full.csv` |
| Full-dataset RBG | 81 | 81 | none | `exp4_full_rbg_summary.csv` |

The mismatch experiment used 100 fixed size-eight batches from four datasets.
For each batch it injected exactly 0, 1, or 2 legal reference outcomes outside
the candidate sets and evaluated assumed bounds 0 through 3. When the assumed
bound covered the actual omissions, all confirmed answers were correct. When
the bound was too small, some wrong answers were confirmed before a violation
could be detected. The event-level records retain both the first confirmation
step and later violation status.

The relaxed-budget experiment used the fixed V27 batches of sizes 16, 24, and
32. Static search and RQDP were given 60 seconds, two million expanded states,
and a 4 GiB per-process virtual-memory cap. There were 16 workers. RBG was
evaluated for first-action availability and on-reference execution, not as an
exact worst-case planner at these sizes. Completion denominators include all
planned tasks. Paired reference-path differences use only tasks where both
methods returned a certified path, and their sample counts are explicit.

The Table 3 audit uses every complete size-eight batch, unit costs, omission
bound 1, and half-count thresholds. Five finite-state baselines use the same
120,000-state predeclared enumeration cap. All methods have a 60-second hard
limit and a 4 GiB process memory limit. A cell contains a numerical mean only
when every planned task for that method and dataset completed. Otherwise the
cell reports `limit_exceeded (completed/total)`. Runtime fields in this
eight-worker cost scan are diagnostic; they are not low-concurrency latency
measurements.

The unpartitioned RBG experiment uses three threshold settings derived from
the reference positive counts of each full dataset: half, equal, and 10% above.
These are retrospective diagnostic workloads, not prospectively chosen business
queries. It uses one worker and three timing repetitions. The per-step timing
measures `normalize` plus `choose`; total elapsed time also includes state
updates. The assets, Hospital, and Beers reference outcomes all belong to the
input candidate sets. Some near or high thresholds require inspecting almost
every record, as shown in the unfiltered summary.

`integrity_report.json` checks expected row counts, key uniqueness, required
fields, common source commit, coverage of planned methods, and reference-answer
consistency. The original raw file and metadata from experiment 2, before
deterministic `r_true` and CPU-model enrichment, are retained in `exp2/`.
The final raw SHA-256 is recorded in the integrity report. The original
experiment 1 metadata are retained in `exp1/run_meta_before_hardware_detail.json`.
