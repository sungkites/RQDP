"""Matched residual-only ablation for the relaxed-budget exact search."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import statistics
import time
from collections import defaultdict

from common import (OUT, TaskRSS, base_row, run_meta, selected_batches,
                    status_from_exception, write_csv, write_meta)
from exp2_relaxed_budget import completion, worker_init
from kernel import Kernel


def run_one(job):
    meta, omega, records, radius, cost_mode, time_limit, state_limit = job
    row = base_row(meta, "residual", None, radius, cost_mode)
    row["task_id"] += f":r{radius}:{cost_mode}"
    domains = [record["domain"] for record in records]
    truth = [record["truth"] for record in records]
    row["r_true"] = sum(value not in domain for value, domain in zip(truth, domains))
    row["reference_valid"] = row["r_true"] <= radius
    costs = [1 if cost_mode == "unit" else record["cost_h"] for record in records]
    thresholds = [(len(records) + 1) // 2] * len(omega[0])
    started = time.perf_counter()
    engine = None
    with TaskRSS() as monitor:
        try:
            engine = Kernel(domains, costs, omega, thresholds, radius,
                            mode="residual", limit=state_limit, time_limit=time_limit)
            value, _ = engine.plan(engine.start)
            row["worst_case_cost"] = value[0]
            row["first_action"] = value[1]
            row["status"] = "completed"
            row["elapsed_ms"] = round(1000 * (time.perf_counter() - started), 3)
            if row["reference_valid"]:
                try:
                    path = engine.trace(truth)
                    row["reference_path_status"] = path["status"]
                    if path["status"] == "certified":
                        row["reference_path_cost"] = path["cost"]
                except (RuntimeError, MemoryError) as error:
                    row["reference_path_status"] = status_from_exception(error)
                    row["reference_path_error"] = str(error)
            else:
                row["reference_path_status"] = "outside_model"
        except (RuntimeError, MemoryError) as error:
            row["status"] = status_from_exception(error)
            row["error"] = str(error)
        row["expanded_states"] = engine.expanded if engine is not None else 0
        if row["elapsed_ms"] is None:
            row["elapsed_ms"] = round(1000 * (time.perf_counter() - started), 3)
    row["peak_rss_mb"] = monitor.mb
    return row


def paired_summary(residual_rows, prior_rows):
    old = defaultdict(dict)
    for row in prior_rows:
        old[row["task_id"]][row["method"]] = row
    grouped = defaultdict(list)
    for row in residual_rows:
        peers = old[row["task_id"]]
        assert {"static", "rqdp"} <= peers.keys()
        grouped[(row["dataset"], row["size"])].append((row, peers["static"], peers["rqdp"]))
    result = []
    for (dataset, size), group in sorted(grouped.items()):
        both = [(res, rqdp) for res, _, rqdp in group
                if res["status"] == rqdp["status"] == "completed"]
        disagree = sum(res["worst_case_cost"] != rqdp["worst_case_cost"] for res, rqdp in both)
        assert disagree == 0, (dataset, size, disagree)
        ratios = [res["expanded_states"] / rqdp["expanded_states"]
                  for res, rqdp in both if rqdp["expanded_states"] > 0]
        result.append(dict(dataset=dataset, size=size, n_total=len(group),
                           residual_completed=sum(res["status"] == "completed" for res, _, _ in group),
                           static_completed=sum(static["status"] == "completed" for _, static, _ in group),
                           rqdp_completed=sum(rqdp["status"] == "completed" for _, _, rqdp in group),
                           both_completed=len(both), value_disagreements=disagree,
                           rqdp_only_completed=sum(res["status"] != "completed" and rqdp["status"] == "completed"
                                                   for res, _, rqdp in group),
                           residual_only_completed=sum(res["status"] == "completed" and rqdp["status"] != "completed"
                                                       for res, _, rqdp in group),
                           median_residual_over_rqdp_expanded=round(statistics.median(ratios), 4) if ratios else None))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--time-limit", type=float, default=60)
    parser.add_argument("--state-limit", type=int, default=2000000)
    parser.add_argument("--memory-limit-gib", type=float, default=4)
    args = parser.parse_args()
    jobs = [(meta, omega, records, radius, mode, args.time_limit, args.state_limit)
            for meta, omega, records in selected_batches((16, 24, 32))
            for radius in (0, 1, 2) for mode in ("unit", "heterogeneous")]
    if args.dry_run:
        jobs = [next(job for job in jobs if job[0]["dataset"] == name and job[3] == radius)
                for name, radius in (("flights", 0), ("assets", 1), ("hospital", 1),
                                     ("beers", 2))]
    workers = 1 if args.dry_run else args.workers
    output = OUT / "dry_run" / "exp5" if args.dry_run else OUT
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    raw = output / "exp5_residual_raw.jsonl"
    with raw.open("x", encoding="utf-8") as stream:
        if workers == 1:
            for job in jobs:
                row = run_one(job)
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
        else:
            with mp.Pool(workers, initializer=worker_init,
                         initargs=(args.memory_limit_gib,), maxtasksperchild=1) as pool:
                for row in pool.imap_unordered(run_one, jobs, chunksize=1):
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    if len(rows) % 100 == 0:
                        print(f"completed_rows={len(rows)}/{len(jobs)}", flush=True)
    write_csv(output / "exp5_residual_completion.csv", completion(rows))
    prior_path = OUT / "exp2_relaxed_budget_raw.jsonl"
    if prior_path.exists() and not args.dry_run:
        prior = [json.loads(line) for line in prior_path.open(encoding="utf-8")]
        write_csv(output / "exp5_ablation_paired.csv", paired_summary(rows, prior))
    write_meta(output / "run_meta.json" if args.dry_run else output / "exp5" / "run_meta.json",
               run_meta("exp5", workers, args.time_limit, args.state_limit,
                        dict(dry_run=args.dry_run, jobs=len(jobs),
                             per_process_memory_limit_gib=args.memory_limit_gib,
                             rss_sampling_interval_ms=5,
                             comparison="Same fixed batches and limits as exp2; paired values and expanded states")))
    print(json.dumps(dict(jobs=len(rows), statuses=dict(__import__("collections").Counter(
        row["status"] for row in rows))), indent=2))


if __name__ == "__main__":
    mp.freeze_support()
    main()
