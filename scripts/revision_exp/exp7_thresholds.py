"""Worst-case and reference-path sensitivity to five fixed query thresholds."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import statistics
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import OUT, TaskRSS, base_row, run_meta, selected_batches, write_csv, write_meta
from dominance import Dominance
from isolated import run_isolated
from residual_bound_greedy import ResidualBoundGreedy

THRESHOLDS = ((2, 2), (4, 4), (6, 6), (2, 6), (6, 2))
METHODS = ("rqdp", "rbg")


def initial_row(meta, omega, records, thresholds, method):
    truth = [record["truth"] for record in records]
    domains = [record["domain"] for record in records]
    r_true = sum(value not in domain for value, domain in zip(truth, domains))
    row = base_row(meta, method, r_true, 1)
    row["task_id"] += f":k{thresholds[0]}-{thresholds[1]}:r1:unit"
    row.update(thresholds=thresholds, reference_valid=r_true <= 1,
               true_answers=tuple(int(sum(omega[value][j] for value in truth) >= thresholds[j])
                                  for j in range(len(thresholds))))
    return row


def worker(job):
    meta, omega, records, thresholds, method = job
    row = initial_row(*job)
    domains = [record["domain"] for record in records]
    truth = [record["truth"] for record in records]
    started = time.perf_counter()
    with TaskRSS() as monitor:
        if method == "rqdp":
            engine = Dominance(domains, [1] * 8, omega, thresholds, 1,
                               time_limit=60, limit=2000000)
            row["worst_case_cost"] = engine.plan(engine.start)[0][0]
            row["expanded_states"] = engine.expanded
        else:
            engine = ResidualBoundGreedy(domains, [1] * 8, omega, thresholds, 1)
            row["worst_case_cost"] = engine.worst_cost(engine.start)
            row["expanded_states"] = engine.worst_cost.cache_info().currsize
        if row["reference_valid"]:
            path = engine.trace(truth) if method == "rqdp" else engine.reference_path(truth)
            row["reference_path_status"] = path["status"]
            if path["status"] == "certified":
                row["reference_path_cost"] = path["cost"] if method == "rqdp" else path["reference_cost"]
                row["wrong_confirmed_answers"] = sum(a != b for a, b in zip(path["answer"],
                                                                               row["true_answers"]))
        else:
            row["reference_path_status"] = "outside_model"
        row["status"] = "completed"
        row["elapsed_ms"] = round(1000 * (time.perf_counter() - started), 3)
    row["peak_rss_mb"] = monitor.mb
    return row


def summarize(rows):
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = (row["dataset"], tuple(row["thresholds"]))
        grouped[key][row["task_id"]][row["method"]] = row
    out = []
    for (dataset, thresholds), tasks in sorted(grouped.items()):
        paired = [(methods["rqdp"], methods["rbg"]) for methods in tasks.values()
                  if methods["rqdp"]["status"] == methods["rbg"]["status"] == "completed"]
        gaps = [greedy["worst_case_cost"] - exact["worst_case_cost"] for exact, greedy in paired]
        assert all(gap >= 0 for gap in gaps), (dataset, thresholds)
        out.append(dict(dataset=dataset, thresholds=f"{thresholds[0]}-{thresholds[1]}",
                        n_total=len(tasks), n_paired=len(paired),
                        rqdp_completed=sum(methods["rqdp"]["status"] == "completed"
                                           for methods in tasks.values()),
                        rbg_completed=sum(methods["rbg"]["status"] == "completed"
                                          for methods in tasks.values()),
                        mean_rbg_minus_optimal_worst=round(statistics.fmean(gaps), 4) if gaps else None,
                        max_rbg_minus_optimal_worst=max(gaps) if gaps else None,
                        exact_match_count=sum(gap == 0 for gap in gaps),
                        wrong_confirmed_answers=sum(row.get("wrong_confirmed_answers", 0)
                                                    for methods in tasks.values() for row in methods.values())))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--hard-seconds", type=float, default=60)
    parser.add_argument("--memory-limit-gib", type=float, default=4)
    args = parser.parse_args()
    batches = selected_batches((8,))
    jobs = [(m, o, r, thresholds, method) for m, o, r in batches
            for thresholds in THRESHOLDS for method in METHODS]
    if args.dry_run:
        jobs = [next(job for job in jobs if job[0]["dataset"] == dataset
                     and job[3] == thresholds and job[4] == method)
                for dataset, thresholds, method in
                (("flights", (2, 2), "rqdp"), ("assets", (4, 4), "rbg"),
                 ("hospital", (2, 6), "rqdp"), ("beers", (6, 2), "rbg"))]
    output = OUT / "dry_run" / "exp7" if args.dry_run else OUT
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with (output / "exp7_thresholds_raw.jsonl").open("x", encoding="utf-8") as stream:
        if args.dry_run:
            for job in jobs:
                row = run_isolated(worker, job, initial_row(*job),
                                   args.hard_seconds, args.memory_limit_gib)
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(run_isolated, worker, job, initial_row(*job),
                                           args.hard_seconds, args.memory_limit_gib) for job in jobs]
                for future in as_completed(futures):
                    row = future.result()
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    if len(rows) % 100 == 0:
                        print(f"completed_rows={len(rows)}/{len(jobs)}", flush=True)
    if not args.dry_run:
        write_csv(output / "exp7_thresholds_summary.csv", summarize(rows))
    write_meta(output / "run_meta.json" if args.dry_run else output / "exp7" / "run_meta.json",
               run_meta("exp7", 1 if args.dry_run else args.workers, args.hard_seconds,
                        2000000, dict(dry_run=args.dry_run, jobs=len(jobs),
                                      thresholds=THRESHOLDS, radius=1, cost_mode="unit",
                                      memory_limit_gib=args.memory_limit_gib)))
    print(json.dumps(dict(jobs=len(rows), statuses=dict(__import__("collections").Counter(
        row["status"] for row in rows))), indent=2))


if __name__ == "__main__":
    mp.freeze_support()
    main()
