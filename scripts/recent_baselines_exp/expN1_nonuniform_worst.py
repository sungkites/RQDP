"""Matched size-eight comparison; dry-run uses five preselected batches."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "scripts" / "revision_exp"),
                str(REPO / "src"), str(REPO / "artifacts" / "v27")]

from common import run_meta, selected_batches, status_from_exception, task_key, write_csv, write_meta
from exp3_table3_audit import allowed_count, allowed_worlds
from bounded_task import run_isolated
from recent_policies import BoundSelection, FiniteSelection
from robust_baselines import Finite
from dominance import Dominance
from anytime import AnytimeDominance
from residual_bound_greedy import ResidualBoundGreedy

OUT = REPO / "results" / "recent_baselines_exp"
FINITE = ("ig", "ec2", "asr", "pairs", "minimax_rollout", "qgr_greedy", "asrn_greedy")
METHODS = FINITE + ("three_r", "mes_risk", "rbg", "rqdp", "rqdp_a")
DRY_METHODS = ("qgr_greedy", "asrn_greedy", "three_r", "mes_risk", "rbg", "rqdp")


def fixed_batches():
    batches = selected_batches((8,))
    return [item for dataset, count in (("flights", 10), ("assets", 30),
                                        ("hospital", 30), ("beers", 30))
            for item in [x for x in batches if x[0]["dataset"] == dataset][:count]]


def thresholds_for(omega, mode):
    dimensions = len(omega[0])
    if mode == "half":
        return (4,) * dimensions
    if mode == "biased":
        assert dimensions in (2, 3)
        return (2, 6) if dimensions == 2 else (2, 4, 6)
    raise ValueError(mode)


def base_row(meta, omega, records, mode, method, cap):
    condition = f"{task_key(meta)}:{mode}:r1:cost_h"
    truth = tuple(r["truth"] for r in records)
    domains = tuple(tuple(r["domain"]) for r in records)
    radius = 1
    return dict(task_id=f"{condition}:{method}", condition_id=condition,
                dataset=meta["dataset"], size=8, method=method,
                cost_mode="cost_h", threshold_mode=mode,
                thresholds=thresholds_for(omega, mode), r_set=radius,
                r_true=sum(o not in d for o, d in zip(truth, domains)),
                status=None, elapsed_ms=None, worst_cost=None, ref_cost=None,
                verified_frac=None, wrong_answer=None, peak_rss_mb=None,
                allowed_states=allowed_count(domains, len(omega), radius),
                finite_state_cap=cap, first_action_ms=None)


def _finite_reference(solver, worlds, truth):
    # Reuse the finite solver's full-feedback partitions for reference tracing.
    state = solver.full
    cost = inspections = 0
    while not solver.pure(state):
        action = solver.action(state, solver._recent_method)
        feedback = truth[action]
        child = next((part for part in solver.parts(state, action)
                      if worlds[next(solver.indices(part))][action] == feedback), None)
        if child is None:
            return dict(status="model_violation", ref_cost=cost,
                        inspections=inspections, answer=None)
        cost += solver.costs[action]
        inspections += 1
        state = child
    return dict(status="completed", ref_cost=cost,
                inspections=inspections,
                answer=solver.labels[next(solver.indices(state))])


def worker(job):
    meta, omega, records, mode, method, cap = job
    row = base_row(*job)
    domains = [r["domain"] for r in records]
    truth = tuple(r["truth"] for r in records)
    costs = [r["cost_h"] for r in records]
    thresholds = row["thresholds"]
    actual = tuple(int(sum(omega[o][j] for o in truth) >= k)
                   for j, k in enumerate(thresholds))
    started = time.perf_counter()
    if method in FINITE and row["allowed_states"] > cap:
        row.update(status="state_limit", error="predeclared finite-world cap",
                   elapsed_ms=round(1000 * (time.perf_counter() - started), 3))
        return row
    try:
        if method in FINITE:
            worlds = tuple(allowed_worlds(domains, len(omega), 1))
            assert len(worlds) == row["allowed_states"]
            labels = tuple(tuple(int(sum(omega[o][j] for o in world) >= k)
                                 for j, k in enumerate(thresholds)) for world in worlds)
            tick = time.perf_counter()
            if method in ("qgr_greedy", "asrn_greedy"):
                engine = FiniteSelection(worlds, labels, costs, method)
                row["first_action"] = engine.first_action()
                row["first_action_ms"] = round(1000 * (time.perf_counter() - tick), 4)
                row["worst_cost"] = engine.worst_cost()
                path = engine.reference_path(truth)
            else:
                engine = Finite(worlds, labels, costs)
                engine._recent_method = method
                row["first_action"] = (-1 if engine.pure(engine.full)
                                       else engine.action(engine.full, method))
                row["first_action_ms"] = round(1000 * (time.perf_counter() - tick), 4)
                stats, _ = engine.evaluate(method)
                row["worst_cost"] = stats["worst"]
                path = _finite_reference(engine, worlds, truth)
        elif method in ("three_r", "mes_risk"):
            tick = time.perf_counter()
            engine = BoundSelection(domains, costs, omega, thresholds, 1, method)
            row["first_action"] = engine.first_action()
            row["first_action_ms"] = round(1000 * (time.perf_counter() - tick), 4)
            row["worst_cost"] = engine.worst_cost()
            path = engine.reference_path(truth)
        elif method == "rbg":
            tick = time.perf_counter()
            engine = ResidualBoundGreedy(domains, costs, omega, thresholds, 1)
            row["first_action"] = engine.choose(engine.start)
            row["first_action_ms"] = round(1000 * (time.perf_counter() - tick), 4)
            row["worst_cost"] = engine.worst_cost(engine.start)
            path = engine.reference_path(truth)
            path = dict(status="completed" if path["status"] == "certified" else "model_violation",
                        ref_cost=path.get("reference_cost"),
                        inspections=path.get("inspections"), answer=path.get("answer"))
        else:
            tick = time.perf_counter()
            cls = Dominance if method == "rqdp" else AnytimeDominance
            engine = cls(domains, costs, omega, thresholds, 1,
                         limit=2_000_000, time_limit=60)
            planned, _ = engine.plan(engine.start)
            row["first_action"] = planned[-1]
            row["first_action_ms"] = round(1000 * (time.perf_counter() - tick), 4)
            row["worst_cost"] = planned[0]
            traced = engine.trace(truth)
            path = dict(status="completed" if traced["status"] == "certified" else "model_violation",
                        ref_cost=traced.get("cost"), inspections=traced.get("steps"),
                        answer=traced.get("answer"))
        if row["r_true"] <= 1:
            assert path["status"] == "completed", path
            wrong = sum(a != b for a, b in zip(path["answer"], actual))
            assert wrong == 0, (method, row["condition_id"], wrong)
        else:
            wrong = None
        row.update(status=path["status"], ref_cost=path["ref_cost"],
                   verified_frac=round(path["inspections"] / 8, 6)
                   if path["inspections"] is not None else None,
                   wrong_answer=wrong)
    except (RuntimeError, MemoryError) as error:
        row.update(status=status_from_exception(error), error=str(error))
    row["elapsed_ms"] = round(1000 * (time.perf_counter() - started), 3)
    return row


def summary(rows, methods):
    conditions = defaultdict(dict)
    for row in rows:
        conditions[row["condition_id"]][row["method"]] = row
    grouped = defaultdict(list)
    for items in conditions.values():
        for row in items.values():
            grouped[(row["dataset"], row["threshold_mode"], row["method"])].append(
                (row, items.get("rqdp")))
    result = []
    for (dataset, mode, method), items in sorted(grouped.items()):
        paired = [(row, exact) for row, exact in items
                  if exact and row["status"] == exact["status"] == "completed"]
        result.append(dict(dataset=dataset, threshold_mode=mode, method=method,
                           completed=sum(row["status"] == "completed" for row, _ in items),
                           total=len(items), paired=len(paired),
                           mean_worst_paired=round(statistics.fmean(row["worst_cost"]
                               for row, _ in paired), 4) if paired else None,
                           mean_rqdp_worst_paired=round(statistics.fmean(exact["worst_cost"]
                               for _, exact in paired), 4) if paired else None,
                           mean_increase_pct=round(statistics.fmean(
                               100 * (row["worst_cost"] - exact["worst_cost"])
                               / exact["worst_cost"] for row, exact in paired
                               if exact["worst_cost"] > 0), 4)
                               if any(exact["worst_cost"] > 0 for _, exact in paired) else None,
                           mean_ref_cost_paired=round(statistics.fmean(row["ref_cost"]
                               for row, _ in paired), 4) if paired else None))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-all", action="store_true",
                        help="five fixed batches with every planned method")
    parser.add_argument("--dry-run-tag", default=None,
                        help="new single-directory name under dry_run; never overwrites")
    parser.add_argument("--run-tag", help="save a formal rerun in a separate subdirectory")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--hard-seconds", type=float, default=60)
    parser.add_argument("--memory-limit-gib", type=float, default=4)
    parser.add_argument("--finite-cap", type=int, default=120_000)
    args = parser.parse_args()
    assert args.workers in (1, 8, 16)
    if args.run_tag is not None:
        assert not (args.dry_run or args.dry_run_all)
        assert Path(args.run_tag).name == args.run_tag and args.run_tag not in (".", "..")
    if args.dry_run_tag is not None:
        assert (args.dry_run or args.dry_run_all)
        assert Path(args.dry_run_tag).name == args.dry_run_tag
        assert args.dry_run_tag not in (".", "..")
    batches = fixed_batches()
    assert Counter(m["dataset"] for m, _, _ in batches) == {
        "flights": 10, "assets": 30, "hospital": 30, "beers": 30}
    methods = METHODS
    if args.dry_run or args.dry_run_all:
        batches = ([x for x in batches if x[0]["dataset"] == "flights"][:2]
                   + [next(x for x in batches if x[0]["dataset"] == ds)
                      for ds in ("assets", "hospital", "beers")])
        methods = METHODS if args.dry_run_all else DRY_METHODS
    jobs = [(meta, omega, records, mode, method, args.finite_cap)
            for meta, omega, records in batches
            for mode in ("half", "biased") for method in methods]
    output = (OUT / "dry_run" / (args.dry_run_tag or "n1_all") if args.dry_run_all else
              OUT / "dry_run" / (args.dry_run_tag or "n1") if args.dry_run else
              OUT / args.run_tag if args.run_tag else OUT)
    output.mkdir(parents=True, exist_ok=True)
    meta = run_meta("N1", 1 if args.dry_run or args.dry_run_all else args.workers,
                    args.hard_seconds, 2_000_000,
                    dict(dry_run=args.dry_run or args.dry_run_all, batch_count=len(batches),
                         jobs=len(jobs), methods=methods,
                         finite_state_cap=args.finite_cap,
                         memory_limit_gib=args.memory_limit_gib,
                         source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in (HERE / "recent_policies.py", HERE / "bounded_task.py", Path(__file__))}))
    write_meta(output / "run_meta.json", meta)
    rows = []
    with (output / "expN1_nonuniform_worst_raw.jsonl").open("x", encoding="utf-8") as stream:
        if args.dry_run or args.dry_run_all:
            for job in jobs:
                row = run_isolated(worker, job, base_row(*job),
                                   args.hard_seconds, args.memory_limit_gib)
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                print(row["dataset"], row["threshold_mode"], row["method"],
                      row["status"], row["elapsed_ms"], flush=True)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(run_isolated, worker, job, base_row(*job),
                                       args.hard_seconds, args.memory_limit_gib) for job in jobs]
                for future in as_completed(futures):
                    row = future.result()
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
    write_csv(output / "expN1_nonuniform_worst_summary.csv", summary(rows, methods))
    print(json.dumps(dict(rows=len(rows), statuses=dict(Counter(row["status"] for row in rows)),
                          allowed_states={f"{dataset}:{count}": total
                                          for (dataset, count), total in Counter(
                                              (r["dataset"], r["allowed_states"])
                                              for r in rows).items()}), indent=2))


if __name__ == "__main__":
    mp.freeze_support()
    main()
