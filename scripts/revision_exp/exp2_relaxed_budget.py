"""Matched relaxed-budget static/RQDP/RBG study on fixed V27 batches."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics
import time
from collections import defaultdict

from common import (OUT, TaskRSS, base_row, run_meta, selected_batches,
                    status_from_exception, write_csv, write_meta, write_rows)
from kernel import Kernel
from dominance import Dominance
from residual_bound_greedy import ResidualBoundGreedy


def worker_init(memory_limit_gib):
    if os.name != "nt":
        import resource
        cap = int(memory_limit_gib * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


def run_one(job):
    meta, omega, records, radius, cost_mode, method, time_limit, state_limit = job
    row = base_row(meta, method, None, radius, cost_mode)
    row["task_id"] += f":r{radius}:{cost_mode}"
    domains = [r["domain"] for r in records]
    truth = [r["truth"] for r in records]
    row["r_true"] = sum(t not in d for t, d in zip(truth, domains))
    costs = [1 if cost_mode == "unit" else r["cost_h"] for r in records]
    thresholds = [(len(records) + 1) // 2] * len(omega[0])
    row["reference_valid"] = row["r_true"] <= radius
    started = time.perf_counter()
    with TaskRSS() as memory:
        try:
            if method == "static":
                engine = Kernel(domains, costs, omega, thresholds, radius,
                                mode="static", limit=state_limit, time_limit=time_limit)
            elif method == "rqdp":
                engine = Dominance(domains, costs, omega, thresholds, radius,
                                   limit=state_limit, time_limit=time_limit)
            else:
                engine = ResidualBoundGreedy(domains, costs, omega, thresholds, radius)
            if method == "rbg":
                row["first_action"] = engine.choose(engine.start)
                row["status"] = "completed"
            else:
                value, _ = engine.plan(engine.start)
                row["worst_case_cost"] = value[0]
                row["first_action"] = value[1]
                row["status"] = "completed"
            row["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
            if row["reference_valid"]:
                try:
                    path = engine.reference_path(truth) if method == "rbg" else engine.trace(truth)
                    row["reference_path_status"] = path["status"]
                    if path["status"] == "certified":
                        row["reference_path_cost"] = path["reference_cost"] if method == "rbg" else path["cost"]
                except (RuntimeError, MemoryError) as path_error:
                    row["reference_path_status"] = status_from_exception(path_error)
                    row["reference_path_error"] = str(path_error)
            else:
                row["reference_path_status"] = "outside_model"
        except (RuntimeError, MemoryError) as exc:
            row["status"] = status_from_exception(exc)
            row["error"] = str(exc)
        row["expanded_states"] = getattr(engine, "expanded", 0) if "engine" in locals() else 0
        if row["elapsed_ms"] is None:
            row["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    row["peak_rss_mb"] = memory.mb
    return row


def completion(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["size"], row["method"])].append(row)
    out = []
    for (size, method), group in sorted(grouped.items()):
        completed = [r for r in group if r["status"] == "completed"]
        for cutoff in (1, 5, 15, 60):
            n = sum(r["elapsed_ms"] <= 1000 * cutoff for r in completed)
            out.append(dict(size=size, method=method, cutoff_s=cutoff,
                            completed=n, n_total=len(group), completion_rate=round(n / len(group), 5),
                            completed_only_median_ms=round(statistics.median(r["elapsed_ms"] for r in completed), 3) if completed else None,
                            timeout=sum(r["status"] == "timeout" for r in group),
                            state_limit=sum(r["status"] == "state_limit" for r in group),
                            memory_limit=sum(r["status"] == "memory_limit" for r in group)))
    return out


def gaps(rows):
    by_key = defaultdict(dict)
    for row in rows:
        by_key[row["task_id"]][row["method"]] = row
    group = defaultdict(list)
    for methods in by_key.values():
        exact = methods.get("rqdp")
        fast = methods.get("rbg")
        if exact:
            key = (exact["size"], exact["dataset"])
            if (fast and exact["status"] == "completed" and fast["status"] == "completed"
                    and exact.get("reference_path_status") == "certified"
                    and fast.get("reference_path_status") == "certified"):
                group[key].append(fast["reference_path_cost"] - exact["reference_path_cost"])
            else:
                group[key].append(None)
    out = []
    for (size, dataset), diffs in sorted(group.items()):
        paired = [v for v in diffs if v is not None]
        out.append(dict(size=size, dataset=dataset, n_paired=len(paired), n_total=len(diffs),
                        mean_rbg_minus_rqdp_reference_cost=round(statistics.fmean(paired), 4) if paired else None,
                        median_rbg_minus_rqdp_reference_cost=statistics.median(paired) if paired else None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--time-limit", type=float, default=60)
    ap.add_argument("--state-limit", type=int, default=2000000)
    ap.add_argument("--memory-limit-gib", type=float, default=4)
    args = ap.parse_args()
    batches = selected_batches((16, 24, 32))
    jobs = [(m, o, r, radius, mode, method, args.time_limit, args.state_limit)
            for m, o, r in batches for radius in (0, 1, 2)
            for mode in ("unit", "heterogeneous")
            for method in ("static", "rqdp", "rbg")]
    if args.dry_run:
        jobs = [next(x for x in jobs if x[0]["dataset"] == ds and x[5] == method)
                for ds, method in (("flights", "static"), ("assets", "rqdp"),
                                   ("hospital", "rbg"), ("beers", "rqdp"))]
    total_gib = __import__("psutil").virtual_memory().total / 2**30
    safe_workers = max(1, int(max(1, total_gib - 32) // args.memory_limit_gib))
    workers = min(args.workers, safe_workers)
    if args.dry_run:
        workers = 1
    output = OUT / "dry_run" / "exp2" if args.dry_run else OUT
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    raw_path = output / "exp2_relaxed_budget_raw.jsonl"
    with raw_path.open("x", encoding="utf-8") as stream:
        if workers == 1:
            iterator = map(run_one, jobs)
            for row in iterator:
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
        else:
            with mp.Pool(workers, initializer=worker_init, initargs=(args.memory_limit_gib,),
                         maxtasksperchild=1) as pool:
                for row in pool.imap_unordered(run_one, jobs, chunksize=1):
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    if len(rows) % 100 == 0:
                        print(f"completed_rows={len(rows)}/{len(jobs)}", flush=True)
    rows.sort(key=lambda r: (r["task_id"], r["method"]))
    write_csv(output / "exp2_anytime_completion.csv", completion(rows))
    write_csv(output / "exp2_paired_rbg_gap.csv", gaps(rows))
    meta_dir = output if args.dry_run else output / "exp2"
    write_meta(meta_dir / "run_meta.json", run_meta("exp2", workers, args.time_limit,
        args.state_limit, dict(dry_run=args.dry_run, jobs=len(jobs),
                               per_process_memory_limit_gib=args.memory_limit_gib,
                               rss_sampling_interval_ms=5,
                               wall_seconds=round(time.perf_counter() - started, 3))))
    print(json.dumps(dict(jobs=len(rows), workers=workers,
        status={s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
        completion=completion(rows), gaps=gaps(rows)), indent=2))


if __name__ == "__main__":
    mp.freeze_support()
    main()
