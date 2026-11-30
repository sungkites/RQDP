"""Controlled candidate-omission mismatch with stepwise certificate auditing."""
from __future__ import annotations

import argparse
import statistics
import time
from collections import defaultdict

from common import (OUT, TaskRSS, base_row, peak_rss_mb, run_meta, seed_order,
                    selected_batches, status_from_exception, write_csv,
                    write_meta, write_rows)
from dominance import Dominance
from residual_bound_greedy import ResidualBoundGreedy


def controlled_truth(meta, omega, records, r_true):
    """Return a legal truth with exactly r_true predicate-level omissions."""
    domains = [tuple(rec["domain"]) for rec in records]
    truth = [rec["truth"] if rec["truth"] in domain else domain[0]
             for rec, domain in zip(records, domains)]
    eligible = [i for i, domain in enumerate(domains) if len(domain) < len(omega)]
    eligible.sort(key=lambda i: seed_order(meta, f"inject:{i}"))
    if len(eligible) < r_true:
        return None
    for i in eligible[:r_true]:
        outside = [v for v in range(len(omega)) if v not in domains[i]]
        truth[i] = outside[0]
    assert all(0 <= v < len(omega) for v in truth)
    assert sum(v not in d for v, d in zip(truth, domains)) == r_true
    return truth


def certificates(engine, ns, z, radius):
    return tuple(1 if lo >= k else 0 if hi < k else None
                 for (lo, hi), k in zip(engine.bounds((tuple(ns), tuple(z), radius)), engine.k))


def _run_one(job, time_limit, state_limit):
    meta, omega, records, r_true, r_set, method = job
    row = base_row(meta, method, r_true, r_set)
    domains = [rec["domain"] for rec in records]
    truth = controlled_truth(meta, omega, records, r_true)
    if truth is None:
        return row | dict(status="ineligible_injection", elapsed_ms=0,
                          expanded_states=0, peak_rss_mb=peak_rss_mb())
    costs = [1] * len(records)
    thresholds = [(len(records) + 1) // 2] * len(omega[0])
    actual = tuple(int(sum(omega[o][j] for o in truth) >= thresholds[j])
                   for j in range(len(thresholds)))
    started = time.perf_counter()
    try:
        if method == "rqdp":
            engine = Dominance(domains, costs, omega, thresholds, r_set,
                               time_limit=time_limit, limit=state_limit)
            optimum, _ = engine.plan(engine.start)
            row["worst_case_cost"] = optimum[0]
        else:
            engine = ResidualBoundGreedy(domains, costs, omega, thresholds, r_set)
            row["worst_case_cost"] = None  # RBG does not optimize this value.
        ns = list(engine.start[0])
        z = [0] * len(thresholds)
        remaining = set(range(len(records)))
        radius = r_set
        cost = 0
        first_confirmed = [None] * len(thresholds)
        wrong_at = []
        observations = []
        violation = False
        while True:
            if time.perf_counter() - started > time_limit:
                row["status"] = "timeout"
                break
            cert = certificates(engine, ns, z, radius)
            for j, answer in enumerate(cert):
                if answer is not None and first_confirmed[j] is None:
                    first_confirmed[j] = dict(step=len(observations), answer=answer,
                                              true_answer=actual[j])
                    if answer != actual[j]:
                        wrong_at.append(j)
            if all(answer is not None for answer in cert):
                row["status"] = "completed"
                break
            state = (tuple(ns), tuple(z), radius)
            if method == "rqdp":
                decision, canonical = engine.plan(state)
                typ = decision[1]
            else:
                canonical = engine.normalize(state)
                typ = engine.choose(canonical)
            active = tuple(j for j, value in enumerate(canonical[1]) if value >= 0)
            signature = engine.signature(typ, active, canonical[2] > 0)
            index = min(i for i in remaining
                        if engine.signature(engine.record_types[i], active,
                                            canonical[2] > 0) == signature)
            original = engine.record_types[index]
            outcome = truth[index]
            extra = int(outcome not in engine.types[original][0])
            observations.append(dict(record=index, outcome=outcome, omission=extra,
                                     confirmed=cert))
            cost += costs[index]
            if extra > radius:
                violation = True
                row["status"] = "model_violation"
                break
            remaining.remove(index)
            ns[original] -= 1
            radius -= extra
            z = [min(k, old + bit) for k, old, bit in zip(thresholds, z, omega[outcome])]
        if wrong_at:
            class_label = "premature_wrong_answer"
        elif violation:
            class_label = "violation_clean"
        elif row["status"] == "completed":
            class_label = "all_correct"
        else:
            class_label = "unfinished"
        row.update(classification=class_label, violation_after_wrong=bool(wrong_at and violation),
                   wrong_query_count=len(wrong_at), correct_confirmed_at_stop=sum(
                       bool(x and x["answer"] == x["true_answer"]) for x in first_confirmed),
                   unconfirmed_at_stop=sum(x is None for x in first_confirmed),
                   unresolved_query_rate=sum(x is None for x in first_confirmed) / len(thresholds),
                   first_confirmed=first_confirmed, truth_answers=actual,
                   reference_path_cost=cost, observations=observations,
                   injected_record_count=r_true)
    except (RuntimeError, MemoryError) as exc:
        row["status"] = status_from_exception(exc)
        row["error"] = str(exc)
    row["elapsed_ms"] = round(1000 * (time.perf_counter() - started), 3)
    row["expanded_states"] = engine.expanded if "engine" in locals() else 0
    row["peak_rss_mb"] = peak_rss_mb()
    return row


def run_one(job, time_limit, state_limit):
    with TaskRSS() as monitor:
        row = _run_one(job, time_limit, state_limit)
    row["peak_rss_mb"] = monitor.mb
    return row


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        for dataset in ("ALL", row["dataset"]):
            grouped[(dataset, row["method"], row["r_true"], row["r_set"])].append(row)
    out = []
    for (dataset, method, rtrue, rset), group in sorted(grouped.items()):
        eligible = [x for x in group if x["status"] != "ineligible_injection"]
        completed = [x for x in eligible if x["status"] == "completed"]
        costs = [x["reference_path_cost"] for x in eligible if "reference_path_cost" in x]
        out.append(dict(dataset=dataset, method=method, r_true=rtrue, r_set=rset,
                        n_total=len(group), n_eligible=len(eligible), n_completed=len(completed),
                        all_correct=sum(x.get("classification") == "all_correct" for x in eligible),
                        violation_clean=sum(x.get("classification") == "violation_clean" for x in eligible),
                        premature_wrong_answer=sum(x.get("classification") == "premature_wrong_answer" for x in eligible),
                        violation_after_wrong=sum(x.get("violation_after_wrong", False) for x in eligible),
                        mean_unresolved_query_rate=round(statistics.fmean(x.get("unresolved_query_rate", 0) for x in eligible), 5) if eligible else None,
                        mean_reference_path_cost=round(statistics.fmean(costs), 4) if costs else None,
                        mean_optimal_worst_cost=round(statistics.fmean(x["worst_case_cost"] for x in eligible if x.get("worst_case_cost") is not None), 4) if method == "rqdp" and any(x.get("worst_case_cost") is not None for x in eligible) else None))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--time-limit", type=float, default=10)
    parser.add_argument("--state-limit", type=int, default=200000)
    args = parser.parse_args()
    batches = selected_batches((8,))
    if args.dry_run:
        # Four datasets, one batch each; five tasks to check mixed outcomes.
        chosen = [next(item for item in batches if item[0]["dataset"] == ds)
                  for ds in ("flights", "assets", "hospital", "beers")]
        jobs = [(m, o, r, rt, rs, method) for (m, o, r), rt, rs, method in
                zip(chosen + chosen[:1], (0, 1, 2, 1, 2), (0, 0, 1, 2, 3),
                    ("rqdp", "rbg", "rbg", "rqdp", "rbg"))]
    else:
        if args.max_batches:
            batches = batches[:args.max_batches]
        jobs = [(m, o, r, rt, rs, method) for m, o, r in batches
                for rt in (0, 1, 2) for rs in (0, 1, 2, 3)
                for method in ("rqdp", "rbg")]
    output = OUT / "dry_run" if args.dry_run else OUT
    rows = [run_one(job, args.time_limit, args.state_limit) for job in jobs]
    write_rows(output / "exp1_r_mismatch_raw.jsonl", rows)
    summary = summarize(rows)
    write_csv(output / "exp1_r_mismatch_summary.csv", summary)
    write_meta(output / "exp1" / "run_meta.json", run_meta(
        "exp1", 1, args.time_limit, args.state_limit,
        dict(dry_run=args.dry_run, jobs=len(jobs), batch_count=len(batches),
             injection="deterministic legal out-of-candidate predicate index",
             rss_sampling_interval_ms=5)))
    print(json.dumps(dict(jobs=len(jobs), statuses={s: sum(x["status"] == s for x in rows)
                             for s in sorted({x["status"] for x in rows})},
                          elapsed_ms=sum(x["elapsed_ms"] for x in rows)), indent=2))
    if args.dry_run:
        for row in summary:
            if row["dataset"] == "ALL":
                print(row)


if __name__ == "__main__":
    import json
    main()
