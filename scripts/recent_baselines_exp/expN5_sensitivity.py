"""Matched Xeon timing of exact planning under omission and cost sensitivity."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
from pathlib import Path
import statistics
import time

from expN1_nonuniform_worst import Dominance, OUT, fixed_batches, status_from_exception, task_key, write_csv
from closeout_runtime import TaskTimeout, deadline, metadata, peak_rss_mb, save_row
from kernel import Kernel

METHODS = ("static", "residual_only", "rqdp")
STEM = "expN5_sensitivity"
TIME_LIMIT = 10
STATE_LIMIT = 200_000


def workloads():
    for meta, omega, records in fixed_batches():
        for radius in (0, 1, 2):
            for cost_mode in ("unit", "cost_h"):
                yield meta, omega, records, radius, cost_mode


def condition_id(meta, radius, cost_mode):
    return f"{task_key(meta)}:half:r{radius}:{cost_mode}"


def measure(job, method, repeat, position):
    meta, omega, records, radius, cost_mode = job
    condition = condition_id(meta, radius, cost_mode)
    domains = [record["domain"] for record in records]
    costs = [1 if cost_mode == "unit" else record["cost_h"] for record in records]
    thresholds = (4,) * len(omega[0])
    row = dict(task_id=f"{condition}:{method}:rep{repeat}", condition_id=condition,
               **meta, method=method, repeat=repeat, order_position=position, threshold_mode="half",
               thresholds=thresholds, r_set=radius,
               r_true=sum(record["truth"] not in d for record, d in zip(records, domains)),
               cost_mode=cost_mode, status=None, worst_cost=None, ref_cost=None,
               verified_frac=None, wrong_answer=None, elapsed_ms=None, peak_rss_mb=None)
    engine = None
    started = time.perf_counter_ns()
    try:
        with deadline(TIME_LIMIT):
            start_solve = time.perf_counter_ns()
            if method == "rqdp":
                engine = Dominance(domains, costs, omega, thresholds, radius,
                                   limit=STATE_LIMIT, time_limit=TIME_LIMIT)
            else:
                mode = "static" if method == "static" else "residual"
                engine = Kernel(domains, costs, omega, thresholds, radius, mode=mode,
                                limit=STATE_LIMIT, time_limit=TIME_LIMIT)
            value, _ = engine.plan(engine.start)
            solve_ms = (time.perf_counter_ns() - start_solve) / 1e6
        row.update(status="completed", worst_cost=value[0], elapsed_ms=solve_ms)
    except TaskTimeout as exc:
        row.update(status="timeout", error=str(exc))
    except (MemoryError, RuntimeError) as exc:
        row.update(status=status_from_exception(exc), error=str(exc))
    if row["elapsed_ms"] is None:
        row["elapsed_ms"] = (time.perf_counter_ns() - started) / 1e6
    row.update(expanded_states=engine.expanded if engine is not None else None,
               peak_rss_mb=peak_rss_mb())
    return row


def summarize(rows):
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        key = (row["dataset"], row["cost_mode"], row["r_set"])
        grouped[key][row["condition_id"]][row["method"]].append(row)
    for (dataset, cost_mode, radius), conditions in sorted(grouped.items()):
        complete = {method: [] for method in METHODS}
        completed_repeats = Counter()
        ratios = []
        paired_values = mismatches = 0
        for repeats_by_method in conditions.values():
            times = {}
            values = set()
            for method, repeats in repeats_by_method.items():
                valid = [r for r in repeats if r["status"] == "completed"]
                completed_repeats[method] += len(valid)
                values.update(r["worst_cost"] for r in valid)
                if len(valid) == 3:
                    times[method] = statistics.median(r["elapsed_ms"] for r in valid)
                    complete[method].append(times[method])
            if "static" in times and "rqdp" in times:
                ratios.append(times["static"] / times["rqdp"])
            if len(times) == len(METHODS):
                paired_values += 1
            mismatches += len(values) > 1
        output = dict(dataset=dataset, cost_mode=cost_mode, r_set=radius, total=len(conditions),
                      paired_static_rqdp=len(ratios),
                      median_static_over_rqdp=statistics.median(ratios) if ratios else None,
                      all_methods_optimum_pairs=paired_values, optimum_mismatches=mismatches)
        for method in METHODS:
            median_times = complete[method]
            output[f"{method}_median_ms"] = statistics.median(median_times) if median_times else None
            output[f"{method}_completed"] = len(median_times)
            output[f"{method}_completion_rate"] = len(median_times) / len(conditions)
            output[f"{method}_completed_repeats"] = completed_repeats[method]
        yield output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jobs = list(workloads())
    assert len(jobs) == 600
    output = OUT
    if args.dry_run:
        jobs = [next(job for job in jobs if job[0]["dataset"] == dataset and job[-2:] == (radius, mode))
                for dataset, radius, mode in (("flights", 0, "unit"), ("assets", 1, "cost_h"),
                                              ("hospital", 2, "unit"), ("beers", 2, "cost_h"))]
        output = OUT / "dry_run" / "n5"
    meta_path = (output if args.dry_run else output / "n5") / "run_meta.json"
    metadata(meta_path, "n5", 1, TIME_LIMIT, STATE_LIMIT,
             [Path(__file__).name, "expN1_nonuniform_worst.py"],
             dry_run=args.dry_run, jobs=len(jobs) * len(METHODS) * 3, repeats=3, methods=METHODS,
             deadline_kind="ITIMER_REAL and solver time guard",
             timing="solver initialization and first exact optimum plus action",
             order="rotate each repeat, reverse initial method order on alternating conditions",
             aggregation="median of three repeats per method and condition, then ratios paired within condition",
             completed_condition="all three repeats completed for that method",
             reference_paths_run=False, memory_limit_gib=None)
    rows = []
    with (output / f"{STEM}_raw.jsonl").open("x", encoding="utf-8") as log:
        for index, job in enumerate(jobs):
            gc.collect()
            order = METHODS if index % 2 == 0 else METHODS[::-1]
            gc.disable()
            try:
                for repeat in range(3):
                    rotation = order[repeat:] + order[:repeat]
                    for position, method in enumerate(rotation):
                        row = measure(job, method, repeat, position)
                        rows.append(row)
                        save_row(log, row)
            finally:
                gc.enable()
            if (index + 1) % 100 == 0:
                log.flush()
                print(f"{index + 1}/{len(jobs)} conditions", flush=True)
    write_csv(output / f"{STEM}_summary.csv", summarize(rows))
    print(Counter(row["status"] for row in rows))


if __name__ == "__main__":
    main()
