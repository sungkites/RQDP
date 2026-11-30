# Figure captions and data provenance

The figure source is `scripts/revision_exp/plot_extension.py`. Each figure is
available as PDF, SVG, and 300-dpi PNG. Values come from the named summary
CSV files, with no smoothing or interpolation beyond lines joining observed
settings. Panel letters are positional and do not refer to independent data.

**Exp. 5, completion and ablation.** (a) Completion within 60 seconds by
batch size for static grouping, residual-only compression, and RQDP. The
denominators are 570, 558, and 522 planned method tasks at sizes 16, 24, and
32. (b) Median ratio of expanded states for residual-only compression versus
RQDP, calculated only where both methods completed; dataset-specific paired
sample sizes are in `exp5_ablation_paired.csv`. A ratio above one favors RQDP.

**Exp. 7, threshold sensitivity.** Mean RBG minus optimal worst inspection
cost over mutually completed size-eight batches for five prespecified query
threshold pairs. Each Flights point has 9 or 10 paired batches; the other
datasets have 29 or 30. An incomplete task is excluded from the paired mean
but remains counted in `exp7_thresholds_summary.csv`. Zero denotes a measured
zero gap, not missing data.

**Exp. 8, larger worst-cost gap and coverage.** (a) Mean RBG minus exact RQDP
worst cost on mutually completed size-16, 24, and 32 batches. (b) Paired
completion as a fraction of every planned batch at each dataset and size.
Hospital size 32 has no paired observations; its missing cost point in panel
(a) is intentionally unplotted, while the zero completion rate appears in
panel (b). The total and paired counts for every point are in
`exp8_large_worst_summary.csv`.
