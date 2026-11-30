"""Unpartitioned predicate workloads, separate from synthetic scaling."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict

from common import OUT, TaskRSS, base_row, run_meta, write_csv, write_meta, write_rows
from residual_bound_greedy import ResidualBoundGreedy
from workloads import DATA


def full_data(dataset):
    data = json.loads((DATA / f"{dataset}_predicates.json").read_text(encoding="utf-8"))
    omega = tuple(tuple(x) for x in data["omega"])
    records = [record for collection in data["collections"]
               for record in collection["records"]]
    return omega, records


def query_thresholds(omega, records, mode):
    positives = [sum(omega[r["truth"]][j] for r in records)
                 for j in range(len(omega[0]))]
    n = len(records)
    if mode == "low":
        thresholds = [max(1, int(0.5 * value)) for value in positives]
    elif mode == "near":
        thresholds = [max(1, min(n, value)) for value in positives]
    else:
        thresholds = [min(n, value + max(1, math.ceil(0.1 * value))) for value in positives]
    return thresholds, positives


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, max(0, int((len(values) - 1) * fraction + .5)))], 4)


def run_one(dataset, mode, r_set, repeat, omega, records):
    n = len(records)
    thresholds, positives = query_thresholds(omega, records, mode)
    meta = dict(dataset=dataset, kind="full", size=n, group=0)
    row = base_row(meta, "rbg", None, r_set)
    row["task_id"] += f":{mode}:r{r_set}:repeat{repeat}"
    row.update(workload_type="full_dataset_predicate_workload", threshold_mode=mode,
               thresholds=thresholds, reference_positive_counts=positives, repeat=repeat)
    domains = [tuple(r["domain"]) for r in records]
    truth = [r["truth"] for r in records]
    r_true = sum(outcome not in domain for outcome, domain in zip(truth, domains))
    row["r_true"] = r_true
    actual = tuple(int(value >= threshold) for value, threshold in zip(positives, thresholds))
    row["reference_answers"] = actual
    started = time.perf_counter()
    with TaskRSS() as memory:
        engine = ResidualBoundGreedy(domains, [1] * n, omega, thresholds, r_set)
        counts = list(engine.start[0])
        known = [0] * len(thresholds)
        radius = r_set
        remaining = set(range(n))
        step_ms = []
        inspections = 0
        while True:
            state = (tuple(counts), tuple(known), radius)
            answers = tuple(1 if lo >= k else 0 if hi < k else None
                            for (lo, hi), k in zip(engine.bounds(state), thresholds))
            if all(a is not None for a in answers):
                row["status"] = "completed"
                row["confirmed_answers"] = answers
                break
            tick = time.perf_counter()
            canonical = engine.normalize(state)
            typ = engine.choose(canonical)
            step_ms.append((time.perf_counter() - tick) * 1000)
            active = tuple(j for j, value in enumerate(canonical[1]) if value >= 0)
            signature = engine.signature(typ, active, canonical[2] > 0)
            i = min(i for i in remaining if engine.signature(
                engine.record_types[i], active, canonical[2] > 0) == signature)
            original = engine.record_types[i]
            outcome = truth[i]
            extra = int(outcome not in engine.types[original][0])
            inspections += 1
            if extra > radius:
                row["status"] = "model_violation"
                row["confirmed_answers"] = answers
                break
            remaining.remove(i)
            counts[original] -= 1
            radius -= extra
            known = [min(k, a + bit) for k, a, bit in zip(thresholds, known, omega[outcome])]
        row.update(reference_path_cost=inspections, inspected_records=inspections,
                   inspected_fraction=round(inspections / n, 6),
                   wrong_confirmed_answers=sum(a is not None and a != b
                                               for a, b in zip(row["confirmed_answers"], actual)),
                   first_action_ms=round(step_ms[0], 4) if step_ms else 0,
                   median_step_ms=round(statistics.median(step_ms), 4) if step_ms else 0,
                   p95_step_ms=percentile(step_ms, .95),
                   p99_step_ms=percentile(step_ms, .99),
                   step_count=len(step_ms),
                   expanded_states=0,
                   elapsed_ms=round((time.perf_counter() - started) * 1000, 3))
    row["peak_rss_mb"] = memory.mb
    return row


def summarize(rows):
    by_key = defaultdict(list)
    for row in rows:
        by_key[(row["dataset"], row["threshold_mode"], row["r_set"])].append(row)
    out = []
    for (dataset, mode, radius), group in sorted(by_key.items()):
        first = group[0]
        out.append(dict(dataset=dataset, size=first["size"], threshold_mode=mode,
                        r_true=first["r_true"], r_set=radius,
                        thresholds=json.dumps(first["thresholds"]),
                        reference_positive_counts=json.dumps(first["reference_positive_counts"]),
                        repeats=len(group),
                        completed=sum(r["status"] == "completed" for r in group),
                        wrong_confirmed_answers=max(r["wrong_confirmed_answers"] for r in group),
                        median_first_action_ms=round(statistics.median(r["first_action_ms"] for r in group), 4),
                        median_step_ms=round(statistics.median(r["median_step_ms"] for r in group), 4),
                        median_p95_step_ms=round(statistics.median(r["p95_step_ms"] for r in group), 4),
                        median_p99_step_ms=round(statistics.median(r["p99_step_ms"] for r in group), 4),
                        median_inspected_fraction=round(statistics.median(r["inspected_fraction"] for r in group), 6),
                        median_total_elapsed_ms=round(statistics.median(r["elapsed_ms"] for r in group), 3),
                        max_peak_rss_mb=max(r["peak_rss_mb"] for r in group)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    datasets = {ds: full_data(ds) for ds in ("assets", "hospital", "beers")}
    jobs = [(ds, mode, radius, repeat, *datasets[ds])
            for ds in datasets for mode in ("low", "near", "high")
            for radius in (0, 1, 2) for repeat in range(3)]
    if args.dry_run:
        jobs = [("assets", "low", 0, 0, *datasets["assets"]),
                ("hospital", "near", 1, 0, *datasets["hospital"]),
                ("beers", "high", 2, 0, *datasets["beers"])]
    rows = [run_one(*job) for job in jobs]
    output = OUT / "dry_run" / "exp4" if args.dry_run else OUT
    write_rows(output / "exp4_full_rbg_raw.jsonl", rows)
    write_csv(output / "exp4_full_rbg_summary.csv", summarize(rows))
    meta_dir = output if args.dry_run else output / "exp4"
    write_meta(meta_dir / "run_meta.json", run_meta("exp4", 1, None, None,
        dict(dry_run=args.dry_run, jobs=len(rows), rss_sampling_interval_ms=5,
             workload_type="full_dataset_predicate_workload",
             threshold_definition="half, equal to, and +10% of reference positive counts; diagnostic query design")))
    print(json.dumps(dict(jobs=len(rows), summary=summarize(rows)), indent=2))


if __name__ == "__main__":
    main()
