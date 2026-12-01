"""All-method matched Stock worst-cost tasks and reference trajectories."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import statistics as st
import time

from stock_common import (FINITE_CAP, MEM_GIB, OUT, PANEL, PILOT_INDICES, STATES, TIME, WORKERS,
                          answer, base_row, batches, inputs, log_row, metadata,
                          status_from_exception, write_csv)
from exp3_table3_audit import allowed_count, allowed_worlds
from bounded_task import run_isolated
from expN1_nonuniform_worst import FINITE, METHODS, _finite_reference
from closeout_runtime import TaskTimeout, deadline
from anytime import AnytimeDominance
from dominance import Dominance
from recent_policies import BoundSelection, FiniteSelection
from residual_bound_greedy import ResidualBoundGreedy
from robust_baselines import Finite


def setup(job):
    index, omega, records, panel, mode, method, radius = job
    row = base_row(index, omega, records, panel, method, radius, "cost_h", mode, 0)
    row["allowed_states"] = allowed_count([r["domain"] for r in records], len(omega), radius)
    return row


def full_feedback_rbg_worst(engine, domains, costs):
    """Evaluate the RBG decision rule on every feasible original feedback."""
    k = engine.k
    omega = engine.omega

    @lru_cache(None)
    def visit(mask, counts, totals, radius):
        state = (counts, totals, radius)
        if engine.certain(state):
            return 0
        canonical = engine.normalize(state)
        typ = engine.choose(canonical)
        active = tuple(j for j, value in enumerate(canonical[1]) if value >= 0)
        signature = engine.signature(typ, active, canonical[2] > 0)
        i = next(i for i, original in enumerate(engine.record_types)
                 if mask & (1 << i) and engine.signature(original, active, canonical[2] > 0) == signature)
        counts = list(counts)
        counts[engine.record_types[i]] -= 1
        remaining = mask ^ (1 << i)
        costs_to_go = []
        for o in (range(len(omega)) if radius else domains[i]):
            delta = int(o not in domains[i])
            updated = tuple(min(threshold, total + bit) for threshold, total, bit in zip(k, totals, omega[o]))
            costs_to_go.append(visit(remaining, tuple(counts), updated, radius - delta))
        return costs[i] + max(costs_to_go)

    result = visit((1 << len(domains)) - 1, *engine.start)
    return result, visit.cache_info().currsize


def worker(job):
    _, omega, records, _, mode, method, radius = job
    row = setup(job)
    domains, costs, truth, thresholds = inputs(omega, records, "cost_h", mode)
    actual = answer(omega, truth, thresholds)
    row["thresholds"] = thresholds
    started = time.perf_counter_ns()
    if method in FINITE and row["allowed_states"] > FINITE_CAP:
        row.update(status="state_limit", error="predeclared finite-world cap",
                   elapsed_ms=(time.perf_counter_ns() - started) / 1e6)
        return row
    path = None
    valid = row["r_true"] <= radius
    try:
        with deadline(TIME):
            if method in FINITE:
                worlds = tuple(allowed_worlds(domains, len(omega), radius))
                assert len(worlds) == row["allowed_states"]
                labels = tuple(answer(omega, world, thresholds) for world in worlds)
                if method in ("qgr_greedy", "asrn_greedy"):
                    engine = FiniteSelection(worlds, labels, costs, method)
                    first = engine.first_action()
                    row["first_action_ms"] = (time.perf_counter_ns() - started) / 1e6
                    row["worst_cost"] = engine.worst_cost()
                    if valid:
                        path = engine.reference_path(truth)
                else:
                    engine = Finite(worlds, labels, costs)
                    engine._recent_method = method
                    first = -1 if engine.pure(engine.full) else engine.action(engine.full, method)
                    row["first_action_ms"] = (time.perf_counter_ns() - started) / 1e6
                    row["worst_cost"] = engine.evaluate(method)[0]["worst"]
                    if valid:
                        path = _finite_reference(engine, worlds, truth)
            elif method in ("three_r", "mes_risk"):
                engine = BoundSelection(domains, costs, omega, thresholds, radius, method)
                first = engine.first_action()
                row["first_action_ms"] = (time.perf_counter_ns() - started) / 1e6
                row["worst_cost"] = engine.worst_cost()
                if valid:
                    path = engine.reference_path(truth)
            elif method == "rbg":
                engine = ResidualBoundGreedy(domains, costs, omega, thresholds, radius)
                first = engine.choose(engine.start)
                row["first_action_ms"] = (time.perf_counter_ns() - started) / 1e6
                row["worst_cost"], row["expanded_states"] = full_feedback_rbg_worst(engine, domains, costs)
                if valid:
                    trace = engine.reference_path(truth)
                    assert trace["status"] == "certified"
                    path = dict(status="completed", ref_cost=trace["reference_cost"],
                                inspections=trace["inspections"], answer=trace["answer"])
            else:
                cls = Dominance if method == "rqdp" else AnytimeDominance
                engine = cls(domains, costs, omega, thresholds, radius, limit=STATES, time_limit=TIME)
                decision = engine.plan(engine.start)[0]
                first = decision[-1]
                row["first_action_ms"] = (time.perf_counter_ns() - started) / 1e6
                row.update(worst_cost=decision[0], expanded_states=engine.expanded)
                if valid:
                    trace = engine.trace(truth)
                    assert trace["status"] == "certified"
                    path = dict(status="completed", ref_cost=trace["cost"],
                                inspections=trace["steps"], answer=trace["answer"])
            row.update(status="completed", first_action=first,
                       reference_path_status="outside_model" if not valid else "completed")
            if valid:
                assert path["status"] == "completed", path
                row.update(ref_cost=path["ref_cost"], verified_frac=path["inspections"] / len(records),
                           wrong_answer=sum(a != b for a, b in zip(path["answer"], actual)))
    except TaskTimeout as exc:
        row.update(status="timeout", error=str(exc))
    except (RuntimeError, MemoryError) as exc:
        row.update(status=status_from_exception(exc), error=str(exc))
    row["elapsed_ms"] = (time.perf_counter_ns() - started) / 1e6
    return row


def summarize(rows):
    exact = {r["condition_id"]: r for r in rows if r["method"] == "rqdp" and r["status"] == "completed"}
    groups = defaultdict(list)
    for row in rows:
        groups[(row["r_set"], row["threshold_mode"], row["method"])].append(row)
    for (radius, mode, method), group in sorted(groups.items()):
        completed = [r for r in group if r["status"] == "completed"]
        pairs = [(r, exact[r["condition_id"]]) for r in completed if r["condition_id"] in exact]
        pct = [100 * (r["worst_cost"] - base["worst_cost"]) / base["worst_cost"]
               for r, base in pairs if base["worst_cost"] > 0]
        ref = [r["ref_cost"] for r, _ in pairs if r["ref_cost"] is not None]
        yield dict(r_set=radius, threshold_mode=mode, method=method, n_total=len(group), completed=len(completed),
                   paired=len(pairs), mean_worst_cost=st.fmean(r["worst_cost"] for r, _ in pairs) if pairs else None,
                   mean_rqdp_worst_cost=st.fmean(base["worst_cost"] for _, base in pairs) if pairs else None,
                   mean_increase_pct=st.fmean(pct) if pct else None,
                   n_reference_paths=len(ref), mean_reference_cost=st.fmean(ref) if ref else None,
                   median_first_action_ms_parallel=st.median(r["first_action_ms"] for r in completed) if completed else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", choices=("all_sources", "nasdaq_held_out"), default=PANEL)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    chosen = list(batches(8, args.panel))[:50]
    if args.dry_run:
        chosen = [b for b in chosen if b[0] in PILOT_INDICES]
    jobs = [(i, omega, records, args.panel, mode, method, radius) for i, omega, records in chosen
            for radius in (0, 1) for mode in ("half", "biased") for method in METHODS]
    out = OUT / "dry_run" / "s2" if args.dry_run else OUT / "s2"
    metadata(out, "S2", WORKERS, args.panel, __file__, len(jobs), args.dry_run,
             method_scope="matched selection-rule adaptations",
             timing="parallel scan diagnostics; includes model construction and first action",
             rbg_worst="all feasible original feedback branches of the RBG selection policy")
    rows = []
    started = time.perf_counter()
    with (out / "expS2_worst_cost_raw.jsonl").open("x", encoding="utf-8") as log:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            pending = [pool.submit(run_isolated, worker, job, setup(job), TIME, MEM_GIB) for job in jobs]
            for future in as_completed(pending):
                row = future.result()
                log_row(log, row)
                rows.append(row)
                if len(rows) % 24 == 0:
                    print(f"{len(rows)}/{len(jobs)} rows", flush=True)
    write_csv(out / "expS2_worst_cost_summary.csv", summarize(rows))
    print(dict(rows=len(rows), statuses=dict(Counter(r["status"] for r in rows)),
               wall_seconds=round(time.perf_counter() - started, 3)), flush=True)


if __name__ == "__main__":
    main()
