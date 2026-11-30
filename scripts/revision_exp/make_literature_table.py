"""Render the measured, same-protocol literature-criterion comparison."""
from __future__ import annotations

import csv
import json
from collections import defaultdict

from common import OUT

DATASETS = (("flights", "Flights"), ("assets", "UniAssets"),
            ("hospital", "Hospital"), ("beers", "Beers"))
METHODS = (("ig", "IG"), ("ec2", r"EC$^2$ \cite{ref37}"),
           ("asr", r"ASR \cite{ref38}"), ("pairs", r"Pairs \cite{ref39}"),
           ("minimax_rollout", r"Rollout \cite{ref48}"), ("rbg", "RBG"),
           ("rqdp", "RQDP"), ("rqdp_a", "RQDP-A"))


def main():
    with (OUT / "exp3_table3_full.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    cells = {(row["dataset"], row["method"]): row for row in rows}
    assert len(cells) == len(DATASETS) * len(METHODS)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Mean worst-case record inspections on size-eight tasks (lower is better).}",
        r"\label{tab:literature_criteria}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Policy & Flights ($N=10$) & UniAssets ($N=145$) & Hospital ($N=100$) & Beers ($N=242$) \\",
        r"\midrule",
    ]
    for method, display in METHODS:
        values = []
        for dataset, _ in DATASETS:
            item = cells[(dataset, method)]
            completed, total = int(item["completed"]), int(item["total"])
            if completed == total:
                value = f'{float(item["mean_worst_cost"]):.2f}'
                if dataset == "flights" and method in ("rqdp", "rqdp_a"):
                    value = r"\textbf{" + value + "}"
            else:
                value = r"\textemdash\,(" + f"{completed}/{total}" + ")"
            values.append(value)
        lines.append(display + " & " + " & ".join(values) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\parbox{\linewidth}{\footnotesize Values were measured under one adapted protocol; they are not numbers copied from the cited papers or runs of their complete systems. All policies use the same admissible states, full-record feedback, unit costs, $r=1$, and half-count thresholds. A dash gives completed/planned tasks when the 60-s time limit, 2-million-state limit, or 120,000-world finite-state cap prevented a full-cell mean.}",
        r"\end{table}",
    ]
    path = OUT / "exp3_literature_comparison.tex"
    if not path.exists():
        with path.open("x", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")
    # Bound-certified values are separate from the raw computability table.
    with (OUT / "exp3_table3_audit_raw.jsonl").open(encoding="utf-8") as stream:
        raw = [json.loads(line) for line in stream]
    exact = defaultdict(list)
    for row in raw:
        if row["method"] == "rqdp_a":
            exact[row["dataset"]].append(row)
    certification = {}
    for dataset, _ in DATASETS:
        expected = int(cells[(dataset, "rqdp_a")]["total"])
        complete = exact[dataset]
        assert len(complete) == expected and all(row["status"] == "completed" for row in complete)
        if dataset != "flights":
            assert all(row["worst_case_cost"] == 8 for row in complete)
        certification[dataset] = dict(n_tasks=expected,
                                      exact_costs=sorted({row["worst_case_cost"] for row in complete}),
                                      all_tasks_at_full_cost=all(row["worst_case_cost"] == 8 for row in complete))
    bound_lines = list(lines[:10])
    bound_lines[2] = r"\caption{Mean worst-case record inspections on size-eight tasks (lower is better).}"
    bound_lines[3] = r"\label{tab:literature_criteria_complete}"
    for method, display in METHODS:
        values = []
        for dataset, _ in DATASETS:
            item = cells[(dataset, method)]
            completed, total = int(item["completed"]), int(item["total"])
            if completed == total:
                value = f'{float(item["mean_worst_cost"]):.2f}'
                if dataset == "flights" and method in ("rqdp", "rqdp_a"):
                    value = r"\textbf{" + value + "}"
            else:
                assert certification[dataset]["all_tasks_at_full_cost"]
                value = r"$8.00^{\dagger}$"
            values.append(value)
        bound_lines.append(display + " & " + " & ".join(values) + r" \\")
    bound_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\parbox{\linewidth}{\footnotesize All columns use adapted policy criteria under the same admissible states, full-record feedback, unit costs, $r=1$, and half-count thresholds. Values without a marker were measured on every planned batch. $\dagger$ denotes an exactly bounded cost, not a completed baseline run: RQDP-A found an optimal worst cost of 8 for every batch in that dataset, while verifying all eight records always costs at most 8. Runtime completion is reported separately. The cited papers did not report these numbers.}",
        r"\end{table}",
    ]
    complete_path = OUT / "exp3_literature_comparison_bound.tex"
    with complete_path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(bound_lines) + "\n")
    with (OUT / "exp3_bound_certification.json").open("x", encoding="utf-8") as stream:
        json.dump(certification, stream, indent=2)
    print(path, complete_path)


if __name__ == "__main__":
    main()
