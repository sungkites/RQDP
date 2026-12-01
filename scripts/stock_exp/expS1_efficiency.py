"""Part A timing and Part B completion of exact Stock planners."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import random
import statistics as st
import time

from stock_common import (MEM_GIB, OUT, PANEL, PILOT_INDICES, STATES, TIME, WORKERS,
                          answer, base_row, batches, inputs, log_row, metadata, project,
                          status_from_exception, write_csv)
from bounded_task import run_isolated
from closeout_runtime import TaskTimeout, deadline, memory_cap, peak_rss_mb
from dominance import Dominance
from kernel import Kernel

METHODS = ("record_dp", "static", "residual_only", "rqdp")
KERNEL_MODES = {"record_dp": "identity", "static": "static", "residual_only": "residual"}


def cases(panel, part, dry_run=False):
    if part == "A":
        for i, omega, records in list(batches(8, panel))[:50]:
            if dry_run and i not in PILOT_INDICES:
                continue
            for dimensions in (2, 3, 4):
                projected, rows = project(omega, records, dimensions)
                for cost in ("unit", "cost_h"):
                    yield i, projected, rows, panel, 1, cost
    else:
        for size in (16, 24, 32):
            for i, omega, records in list(batches(size, panel))[:30]:
                for radius in (0, 1, 2):
                    for cost in ("unit", "cost_h"):
                        yield i, omega, records, panel, radius, cost


def setup(job):
    index, omega, records, panel, radius, cost_mode, method, repeat = job
    return base_row(index, omega, records, panel, method, radius, cost_mode, "half", repeat)


def solve(job):
    _, omega, records, _, radius, cost_mode, method, _ = job
    row = setup(job)
    domains, costs, truth, thresholds = inputs(omega, records, cost_mode, "half")
    row["thresholds"] = thresholds
    start = time.perf_counter_ns()
    try:
        with deadline(TIME):
            clock = time.perf_counter_ns()
            if method == "rqdp":
                engine = Dominance(domains, costs, omega, thresholds, radius, limit=STATES, time_limit=TIME)
            else:
                engine = Kernel(domains, costs, omega, thresholds, radius, mode=KERNEL_MODES[method],
                                limit=STATES, time_limit=TIME)
            decision = engine.plan(engine.start)[0]
            row.update(worst_cost=decision[0], expanded_states=engine.expanded,
                       first_action_ms=(time.perf_counter_ns() - clock) / 1e6)
            row["reference_path_status"] = "outside_model"
            if row["r_true"] <= radius:
                path = engine.trace(truth)
                assert path["status"] == "certified", path
                expected = answer(omega, truth, thresholds)
                row.update(reference_path_status="completed", ref_cost=path["cost"],
                           verified_frac=path["steps"] / len(records),
                           wrong_answer=sum(a != b for a, b in zip(path["answer"], expected)))
            row["status"] = "completed"
    except TaskTimeout as exc:
        row.update(status="timeout", error=str(exc))
    except (MemoryError, RuntimeError) as exc:
        row.update(status=status_from_exception(exc), error=str(exc))
    row.update(elapsed_ms=(time.perf_counter_ns() - start) / 1e6, peak_rss_mb=peak_rss_mb())
    return row


def median_interval(sample):
    if not sample:
        return None, None, None
    rng = random.Random(2749)
    replicates = sorted(st.median(rng.choices(sample, k=len(sample))) for _ in range(2000))
    return replicates[49], replicates[1949], sorted(sample)[int(.1 * (len(sample) - 1))]


def summarize(rows, part):
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        key = (row["size"], row["dimensions"], row["r_set"], row["cost_mode"])
        grouped[key][row["condition_id"]][row["method"]].append(row)
    results = []
    for (size, dims, radius, cost), conditions in sorted(grouped.items()):
        peers = defaultdict(list)
        for group in conditions.values():
            times = {}
            for method, repeats in group.items():
                if all(x["status"] == "completed" for x in repeats):
                    times[method] = (st.median(x["first_action_ms"] for x in repeats), repeats[0]["expanded_states"])
                peers[method].append(times.get(method))
            peers["paired"].append(times)
        for method in (METHODS if part == "A" else METHODS[1:]):
            valid = [value for value in peers[method] if value is not None]
            ratios = [values[method][0] / values["rqdp"][0] for values in peers["paired"]
                      if method in values and "rqdp" in values]
            expansions = [values[method][1] / values["rqdp"][1] for values in peers["paired"]
                          if method in values and "rqdp" in values and values["rqdp"][1] > 0]
            low, high, p10 = median_interval(ratios) if part == "A" else (None, None, None)
            row = dict(part=part, size=size, dimensions=dims, r_set=radius, cost_mode=cost, method=method,
                       n_total=len(conditions), completed=len(valid), median_plan_ms=st.median(x[0] for x in valid) if valid else None,
                       n_paired_rqdp=len(ratios), median_speed_ratio=st.median(ratios) if ratios else None,
                       bootstrap_ci_low=low, bootstrap_ci_high=high, p10_ratio=p10,
                       median_expanded_ratio=st.median(expansions) if expansions else None)
            for seconds in (1, 5, 15, 60):
                count = sum(ms <= seconds * 1000 for ms, _ in valid)
                row[f"complete_by_{seconds}s"] = count
                row[f"completion_rate_{seconds}s"] = count / len(conditions)
            results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("A", "B"), default="A")
    parser.add_argument("--panel", choices=("all_sources", "nasdaq_held_out"), default=PANEL)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run and args.part != "A":
        parser.error("stage-zero dry-run applies to Part A")
    conditions = list(cases(args.panel, args.part, args.dry_run))
    methods = METHODS if args.part == "A" else METHODS[1:]
    repeats = 3 if args.part == "A" else 1
    workers = 1 if args.part == "A" else WORKERS
    out = OUT / "dry_run" / "s1a" if args.dry_run else OUT / f"s1{args.part.lower()}"
    metadata(out, f"S1{args.part}", workers, args.panel, __file__,
             len(conditions) * len(methods) * repeats, args.dry_run, repeats=repeats,
             timing="solver initialization and root exact plan; reference trace excluded",
             order="rotate method order within each group of repetitions; reverse on alternate conditions")
    rows = []
    started = time.perf_counter()
    with (out / "expS1_efficiency_raw.jsonl").open("x", encoding="utf-8") as log:
        if workers == 1:
            memory_cap(MEM_GIB)
            for index, condition in enumerate(conditions):
                order = methods if index % 2 == 0 else methods[::-1]
                gc.collect()
                for repeat in range(repeats):
                    for method in order[repeat:] + order[:repeat]:
                        row = solve((*condition, method, repeat))
                        rows.append(row)
                        log_row(log, row)
        else:
            jobs = [(*condition, method, 0) for condition in conditions for method in methods]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(run_isolated, solve, job, setup(job), TIME, MEM_GIB) for job in jobs]
                for future in as_completed(futures):
                    row = future.result()
                    rows.append(row)
                    log_row(log, row)
    write_csv(out / "expS1_efficiency_summary.csv", summarize(rows, args.part))
    print(dict(rows=len(rows), statuses=dict(Counter(r["status"] for r in rows)),
               wall_seconds=round(time.perf_counter() - started, 3)), flush=True)


if __name__ == "__main__":
    main()
