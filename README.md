# RQDP

Research code and predicate data for *RQDP: Adaptive Verification of Conflicting Data for Reliable Count Queries*.

Residual-Query Dynamic Programming (RQDP) finds verification policies that minimize worst-case cost. It groups records according to the queries still unresolved. RQDP-A uses earlier certification to break cost ties. Residual Bound Greedy (RBG) selects records using count bounds for larger batches.

| Path | Contents |
| --- | --- |
| [`src/`](src/) | Exact solvers and baseline implementations |
| [`artifacts/v27/`](artifacts/v27/) | RBG selector |
| [`data/`](data/) | Derived predicate inputs, including the Stock panel with NASDAQ held out as the reference |
| [`scripts/revision_exp/`](scripts/revision_exp/) | Exact-planning and omission-limit experiments |
| [`scripts/recent_baselines_exp/`](scripts/recent_baselines_exp/) | Matched cost, timing, quality and sensitivity experiments |
| [`scripts/stock_exp/`](scripts/stock_exp/) | Stock experiments |
| [`results/kais/`](results/kais/) | Aggregate CSVs for the manuscript |
| [DATA_CARD.md](DATA_CARD.md) | Data sources and predicate fields |

Use Python 3.12 and install the dependencies with `python -m pip install -r requirements.txt`. From the repository root:

```sh
python src/v16_experiments.py check
python scripts/stock_exp/expS3_scale.py B
```

The second command runs the Stock reference-cost comparison. Run the memory-capped exact experiments on Linux. Each experiment script lists its options under `--help`. Earlier evaluation results are archived in [`results/`](results/).

Funding: Zhejiang Provincial Higher Education Laboratory Work Research Project, grant ZB202677.
