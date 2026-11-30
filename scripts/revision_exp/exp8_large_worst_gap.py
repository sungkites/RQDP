"""Bounded worst-case cost evaluation of RBG beyond eight records."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import statistics
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import OUT, TaskRSS, base_row, run_meta, selected_batches, write_csv, write_meta
from isolated import run_isolated
from residual_bound_greedy import ResidualBoundGreedy


def initial_row(meta, omega, records):
    row = base_row(meta, "rbg", None, 1)
    row["task_id"] += ":r1:unit"
    row["r_true"] = sum(record["truth"] not in record["domain"] for record in records)
    row["reference_valid"] = row["r_true"] <= 1
    row["thresholds"] = [(len(records) + 1) // 2] * len(omega[0])
    return row


def worker(job):
    meta, omega, records = job
    row = initial_row(*job)
    domains = [record["domain"] for record in records]
    thresholds = row["thresholds"]
    started = time.perf_counter()
    with TaskRSS() as monitor:
        engine = ResidualBoundGreedy(domains, [1] * len(records), omega, thresholds, 1)
        row["worst_case_cost"] = engine.worst_cost(engine.start)
        row["expanded_states"] = engine.worst_cost.cache_info().currsize
        row["status"] = "completed"
        row["elapsed_ms"] = round(1000 * (time.perf_counter() - started), 3)
    row["peak_rss_mb"] = monitor.mb
    return row


def summary(rows, prior_rows):
    exact = {row["task_id"]: row for row in prior_rows if row["method"] == "rqdp"}
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["size"])].append(row)
    out = []
    for (dataset, size), subset in sorted(grouped.items()):
        paired = [(row, exact[row["task_id"]]) for row in subset
                  if row["status"] == "completed" and exact[row["task_id"]]["status"] == "completed"]
        gaps = [greedy["worst_case_cost"] - optimum["worst_case_cost"]
                for greedy, optimum in paired]
        assert all(gap >= 0 for gap in gaps), (dataset, size)
        out.append(dict(dataset=dataset, size=size, n_total=len(subset),
                        rbg_completed=sum(row["status"] == "completed" for row in subset),
                        rqdp_completed=sum(exact[row["task_id"]]["status"] == "completed" for row in subset),
                        n_paired=len(paired),
                        mean_rbg_minus_optimal_worst=round(statistics.fmean(gaps), 4) if gaps else None,
                        max_rbg_minus_optimal_worst=max(gaps) if gaps else None,
                        exact_match_count=sum(gap == 0 for gap in gaps),
                        timeout=sum(row["status"] == "timeout" for row in subset),
                        memory_limit=sum(row["status"] == "memory_limit" for row in subset)))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--hard-seconds", type=float, default=60)
    parser.add_argument("--memory-limit-gib", type=float, default=4)
    args = parser.parse_args()
    all_batches = selected_batches((16, 24, 32))
    if args.dry_run:
        jobs = [next(job for job in all_batches if job[0]["dataset"] == dataset
                     and job[0]["size"] == 16)
                for dataset in ("flights", "assets", "hospital", "beers")]
        included_sizes = [16]
    elif args.pilot:
        jobs = []
        for size in (16, 24):
            jobs.extend(next(job for job in all_batches if job[0]["size"] == size
                             and job[0]["dataset"] == dataset)
                        for dataset in ("flights", "assets", "hospital", "beers"))
            jobs.append([job for job in all_batches if job[0]["size"] == size
                         and job[0]["dataset"] == "hospital"][1])
        included_sizes = [16, 24]
    else:
        pilot_path = OUT / "exp8_pilot" / "exp8_large_worst_raw.jsonl"
        pilot = [json.loads(line) for line in pilot_path.open(encoding="utf-8")]
        size24 = [row for row in pilot if row["size"] == 24]
        assert len(size24) == 5
        skip32 = sum(row["status"] != "completed" for row in size24) >= 3
        included_sizes = [16, 24] if skip32 else [16, 24, 32]
        jobs = [job for job in all_batches if job[0]["size"] in included_sizes]
    output = (OUT / "dry_run" / "exp8" if args.dry_run else
              OUT / "exp8_pilot" if args.pilot else OUT)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with (output / "exp8_large_worst_raw.jsonl").open("x", encoding="utf-8") as stream:
        if args.dry_run or args.pilot:
            for job in jobs:
                row = run_isolated(worker, job, initial_row(*job),
                                   args.hard_seconds, args.memory_limit_gib)
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                print(f'{row["task_id"]}: {row["status"]}', flush=True)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(run_isolated, worker, job, initial_row(*job),
                                           args.hard_seconds, args.memory_limit_gib) for job in jobs]
                for future in as_completed(futures):
                    row = future.result()
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    if len(rows) % 25 == 0:
                        print(f"completed_rows={len(rows)}/{len(jobs)}", flush=True)
    if not args.dry_run and not args.pilot:
        prior = [json.loads(line) for line in (OUT / "exp2_relaxed_budget_raw.jsonl").open(encoding="utf-8")]
        write_csv(output / "exp8_large_worst_summary.csv", summary(rows, prior))
    write_meta(output / "run_meta.json" if args.dry_run or args.pilot else output / "exp8" / "run_meta.json",
               run_meta("exp8", 1 if args.dry_run or args.pilot else args.workers,
                        args.hard_seconds, None,
                        dict(dry_run=args.dry_run, pilot=args.pilot, jobs=len(jobs),
                             included_sizes=included_sizes, memory_limit_gib=args.memory_limit_gib,
                             rss_sampling_interval_ms=5,
                             size32_rule="Omit all n32 tasks if >=3 of five fixed n24 pilots hit cap")))
    print(json.dumps(dict(jobs=len(rows), statuses=dict(__import__("collections").Counter(
        row["status"] for row in rows))), indent=2))


if __name__ == "__main__":
    mp.freeze_support()
    main()
