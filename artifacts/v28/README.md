# Additional verification-policy comparisons

`compare_fast_policies.py` reproduces the matched RBG, finite-state EC2, and Pairs comparison reported in the revised manuscript. It uses the fixed batches and predicate data from `artifacts/v27`, with omission allowance 1 and unit inspection costs. The 120,000-state cap is applied before evaluation. The JSONL file records every selected batch, including those above the cap. Run from this directory with `python compare_fast_policies.py`; the script uses the repository's `src` and `artifacts/v27` modules.

`benchmark_lazy.py` and `lazy_dominance.py` test a no-op-aware normalization variant on all size-eight batches. Its values and expanded-state counts agree with the original on all 497 batches, but its timing does not show a stable improvement across datasets. This variant is not used in the manuscript's primary method.

The recorded times are workstation-dependent. The cost and completion comparisons use identical batches, candidate sets, feedback rules, and stopping conditions within each matched experiment. Finite-state EC2 and Pairs are adapted selection rules, not the complete systems described in their source papers.
