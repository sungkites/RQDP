"""Serial Stock first-action and reference-path measurements."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path
import statistics as st
import time

from stock_common import (HERE, OUT, PANEL, ROOT, answer, base_row, batches, metadata, panel_file,
                          log_row, write_csv)
from common import TaskRSS
from exp4_full_rbg import query_thresholds
from serial_experiments import N2A_METHODS, SCALABLE, reference_path, run_one
from stock_rbg import StockRBG

STEMS = {"A": "expS3A_latency", "B": "expS3B_scale_cost", "C": "expS3C_full_dataset"}


def methods(part):
    return N2A_METHODS if part == "A" else SCALABLE


def cases(part, panel=PANEL):
    if part == "C":
        payload = json.loads(panel_file(panel).read_text(encoding="utf-8"))
        omega = tuple(tuple(v) for v in payload["omega"])
        records = payload["collections"][0]["records"]
        for mode in ("low", "near", "high"):
            thresholds, positives = query_thresholds(omega, records, mode)
            for radius in (0, 1, 2):
                for cost in ("unit", "cost_h"):
                    yield 0, omega, records, mode, thresholds, radius, cost, positives
        return
    sizes = ((8, 30), (16, 15)) if part == "A" else ((16, 30), (24, 30), (32, 30))
    for size, count in sizes:
        for i, omega, records in list(batches(size, panel))[:count]:
            thresholds = (size // 2,) * len(omega[0])
            yield i, omega, records, "half", thresholds, 1, "unit" if part == "A" else "cost_h", None


def identity(condition, panel, method, repeat):
    i, omega, records, mode, _, radius, cost, _ = condition
    return base_row(i, omega, records, panel, method, radius, cost, mode, repeat)


def measure(part, condition, panel, method, repeat, order_position):
    _, omega, records, mode, thresholds, radius, cost, positives = condition
    row = identity(condition, panel, method, repeat)
    if part == "C" and method == "rbg":
        raw = measure_full_rbg(omega, records, thresholds, radius, cost, positives)
    else:
        raw = run_one({"A": "n2a", "B": "n2b", "C": "n3"}[part],
                      (row["batch_id"], "stock", omega, records, mode, thresholds, radius, cost, positives),
                      method, repeat, optimized=part == "C")
    return row | raw | {key: row[key] for key in ("task_id", "condition_id", "batch_id")} | {
        "order_position": order_position}


def measure_full_rbg(omega, records, thresholds, radius, cost, positives):
    domains = [tuple(r["domain"]) for r in records]
    costs = [r["cost_h"] if cost == "cost_h" else 1 for r in records]
    truth = [r["truth"] for r in records]
    expected = answer(omega, truth, thresholds)
    gc.collect()
    with TaskRSS() as rss:
        start = time.perf_counter_ns()
        engine = StockRBG(domains, costs, omega, thresholds, radius)
        select_start = time.perf_counter_ns()
        action = engine.choose(engine.start)
        end_first = time.perf_counter_ns()
        selector_ms = (end_first - select_start) / 1e6
        status, paid, inspected, answers, steps = reference_path(engine, truth, "rbg", action, selector_ms)
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    return dict(status=status, thresholds=thresholds, reference_positive_counts=positives,
                first_action=action, first_action_ms=(end_first - start) / 1e6,
                selector_first_ms=selector_ms, median_step_ms=st.median(steps) if steps else None,
                elapsed_ms=elapsed_ms, peak_rss_mb=rss.mb, ref_cost=paid, verified_frac=inspected / len(records),
                reference_answers=expected, confirmed_answers=answers,
                queries_confirmed=sum(a is not None for a in answers),
                wrong_answer=sum(a is not None and a != b for a, b in zip(answers, expected)))


def median(values):
    return st.median(values) if values else None


def mean(values):
    return st.fmean(values) if values else None


def summarize(rows, part):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[(row["size"], row["threshold_mode"], row["r_set"], row["cost_mode"], row["method"])][row["condition_id"]].append(row)
    comparison = {}
    for (*_, method), conditions in groups.items():
        for key, group in conditions.items():
            if len(group) == 3 and all(r["status"] == "completed" for r in group):
                for f in ("ref_cost", "wrong_answer", "first_action", "confirmed_answers"):
                    assert all(r[f] == group[0][f] for r in group), (key, method, f)
                comparison[(key, method)] = group
    for (size, mode, radius, cost, method), conditions in sorted(groups.items()):
        group = [r for lines in conditions.values() for r in lines]
        passed = [(key, comparison[(key, method)]) for key in conditions if (key, method) in comparison]
        status = Counter(r["status"] for r in group)
        row = dict(size=size, threshold_mode=mode, r_set=radius, cost_mode=cost, method=method,
                   complete_conditions=len(passed), total_conditions=len(conditions),
                   completed_runs=status["completed"], total_runs=len(group), state_limit_runs=status["state_limit"],
                   timeout_runs=status["timeout"], memory_limit_runs=status["memory_limit"],
                   median_first_action_ms=median([st.median(r["first_action_ms"] for r in lines) for _, lines in passed]))
        if part == "A":
            eligible = [k for k, lines in conditions.items() if lines[0]["allowed_states"] <= 120_000]
            common = [lines for key, lines in passed if key in eligible and
                      all((key, m) in comparison for m in methods("A"))]
            row.update(finite_eligible_conditions=len(eligible), common_completed_conditions=len(common),
                       common_median_first_action_ms=median([st.median(r["first_action_ms"] for r in lines)
                                                             for lines in common]))
        else:
            deltas = [lines[0]["ref_cost"] - comparison[(key, "rbg")][0]["ref_cost"]
                      for key, lines in passed if (key, "rbg") in comparison]
            confirmed = sum(r["queries_confirmed"] or 0 for r in group)
            wrong = sum(r["wrong_answer"] or 0 for r in group)
            row.update(thresholds=json.dumps(group[0]["thresholds"]), mean_reference_cost=mean([rs[0]["ref_cost"] for _, rs in passed]),
                       rbg_pairs=len(deltas), mean_cost_minus_rbg=mean(deltas),
                       median_step_ms=median([st.median(r["median_step_ms"] for r in lines if r["median_step_ms"] is not None)
                                              for _, lines in passed if lines[0]["median_step_ms"] is not None]),
                       mean_verified_pct=mean([100 * rs[0]["verified_frac"] for _, rs in passed]),
                       wrong_answers=wrong, confirmed_answers=confirmed,
                       answer_accuracy_pct=100 * (confirmed - wrong) / confirmed if confirmed else None)
        yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=STEMS)
    parser.add_argument("--panel", choices=("all_sources", "nasdaq_held_out"), default=PANEL)
    args = parser.parse_args()
    part = args.part
    chosen = list(cases(part, args.panel))
    group = methods(part)
    out = OUT / f"s3{part.lower()}"
    stem = STEMS[part]
    reuse = ROOT / "scripts/recent_baselines_exp"
    dependencies = ["serial_experiments.py"] + (["optimized_bounds.py"] if part == "C" else [])
    metadata(out, f"S3{part}", 1, args.panel, __file__, 3 * len(group) * len(chosen), False,
             repeats=3, optimized_bounds=part == "C", first_action_clock="initialization and first decision",
             task_limits_scope="finite enumeration cap for A; reference-path timing and no exact search for B/C",
             order="rotation across repeats, initial order reversed across adjacent conditions",
             stock_rbg_sha256=hashlib.sha256((HERE / "stock_rbg.py").read_bytes()).hexdigest() if part == "C" else None,
             reuse_sha256={name: hashlib.sha256((reuse / name).read_bytes()).hexdigest() for name in dependencies})
    started = time.perf_counter()
    rows = []
    with (out / (stem + "_raw.jsonl")).open("x", encoding="utf-8") as stream:
        for index, case in enumerate(chosen):
            order = group if index % 2 == 0 else group[::-1]
            for repeat in range(3):
                offset = (index % len(order) + repeat) % len(order)
                for position, method in enumerate(order[offset:] + order[:offset]):
                    row = measure(part, case, args.panel, method, repeat, position)
                    log_row(stream, row)
                    rows.append(row)
            if (index + 1) % 10 == 0:
                stream.flush()
                print(f"S3{part} {index + 1}/{len(chosen)}", flush=True)
    write_csv(out / (stem + "_summary.csv"), summarize(rows, part))
    print(dict(rows=len(rows), statuses=dict(Counter(r["status"] for r in rows)),
               wall_seconds=round(time.perf_counter() - started, 3)), flush=True)


if __name__ == "__main__":
    main()
