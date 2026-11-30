"""Same-condition size-eight worst-cost audit, with explicit finite-state limits."""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import queue as queue_module
import statistics
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import psutil

from common import (OUT, TaskRSS, base_row, run_meta, status_from_exception,
                    write_csv, write_meta, write_rows)
from workloads import groups
from robust_baselines import Finite
from dominance import Dominance
from anytime import AnytimeDominance
from residual_bound_greedy import ResidualBoundGreedy

METHODS = ("ig", "ec2", "asr", "pairs", "minimax_rollout", "rbg", "rqdp", "rqdp_a")


def allowed_count(domains, omega_size, radius):
    coefficients = [1] + [0] * radius
    for domain in domains:
        nxt = [0] * (radius + 1)
        for used, count in enumerate(coefficients):
            nxt[used] += count * len(domain)
            if used < radius:
                nxt[used + 1] += count * (omega_size - len(domain))
        coefficients = nxt
    return sum(coefficients)


def allowed_worlds(domains, omega_size, radius):
    complements = [tuple(i for i in range(omega_size) if i not in d) for d in domains]
    for count in range(radius + 1):
        for omitted_tuple in itertools.combinations(range(len(domains)), count):
            omitted = set(omitted_tuple)
            pools = [complements[i] if i in omitted else tuple(domains[i]) for i in range(len(domains))]
            yield from itertools.product(*pools)


def one(job):
    meta, omega, records, method, cap, time_limit, state_limit = job
    row = base_row(meta, method, None, 1)
    domains = [r["domain"] for r in records]
    row["r_true"] = sum(r["truth"] not in domain for r, domain in zip(records, domains))
    thresholds = [4] * len(omega[0])
    row["allowed_states"] = allowed_count(domains, len(omega), 1)
    row["finite_state_cap"] = cap
    row["status"] = None
    started = time.perf_counter()
    with TaskRSS() as memory:
        try:
            if method in METHODS[:5]:
                if row["allowed_states"] > cap:
                    row["status"] = "state_limit"
                    row["error"] = "predeclared finite-state cap"
                else:
                    worlds = tuple(allowed_worlds(domains, len(omega), 1))
                    assert len(worlds) == row["allowed_states"]
                    labels = tuple(tuple(int(sum(omega[o][j] for o in world) >= 4)
                                         for j in range(len(thresholds))) for world in worlds)
                    solver = Finite(worlds, labels, [1] * 8)
                    stats, _ = solver.evaluate(method)
                    row["worst_case_cost"] = stats["worst"]
                    row["expanded_states"] = solver.expanded
                    row["status"] = "completed"
            elif method == "rbg":
                engine = ResidualBoundGreedy(domains, [1] * 8, omega, thresholds, 1)
                row["worst_case_cost"] = engine.worst_cost(engine.start)
                row["expanded_states"] = engine.worst_cost.cache_info().currsize
                row["status"] = "completed"
            else:
                cls = Dominance if method == "rqdp" else AnytimeDominance
                engine = cls(domains, [1] * 8, omega, thresholds, 1,
                             time_limit=time_limit, limit=state_limit)
                row["worst_case_cost"] = engine.plan(engine.start)[0][0]
                row["expanded_states"] = engine.expanded
                row["status"] = "completed"
        except (RuntimeError, MemoryError) as exc:
            row["status"] = status_from_exception(exc)
            row["error"] = str(exc)
        row["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    row["peak_rss_mb"] = memory.mb
    return row


def child(job, queue):
    try:
        queue.put(one(job))
    except BaseException as exc:
        meta, _, records, method, cap, _, _ = job
        actual = sum(r["truth"] not in r["domain"] for r in records)
        row = base_row(meta, method, actual, 1)
        row.update(status="memory_limit" if isinstance(exc, MemoryError) else "failed",
                   error=repr(exc), elapsed_ms=None, expanded_states=None,
                   peak_rss_mb=None, finite_state_cap=cap)
        queue.put(row)


def isolated(job, hard_seconds, memory_limit_gib):
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=child, args=(job, queue))
    started = time.perf_counter()
    process.start()
    monitor = psutil.Process(process.pid)
    observed_peak = 0
    exceeded = None
    while process.is_alive() and time.perf_counter() - started < hard_seconds:
        try:
            observed_peak = max(observed_peak, monitor.memory_info().rss)
            if observed_peak > memory_limit_gib * 2**30:
                exceeded = "memory_limit"
                break
        except psutil.NoSuchProcess:
            break
        process.join(.05)
    if process.is_alive():
        process.terminate()
        process.join()
        meta, omega, records, method, cap, _, _ = job
        actual = sum(r["truth"] not in r["domain"] for r in records)
        row = base_row(meta, method, actual, 1)
        row.update(status=exceeded or "timeout", elapsed_ms=round(1000 * (time.perf_counter() - started), 3),
                   expanded_states=None, peak_rss_mb=round(observed_peak / 2**20, 3),
                   allowed_states=allowed_count([r["domain"] for r in records], len(omega), 1),
                   finite_state_cap=cap, error="hard resource limit")
    else:
        try:
            row = queue.get(timeout=1)
        except queue_module.Empty:
            meta, omega, records, method, cap, _, _ = job
            actual = sum(r["truth"] not in r["domain"] for r in records)
            row = base_row(meta, method, actual, 1)
            row.update(status="memory_limit" if process.exitcode else "failed",
                       elapsed_ms=round(1000 * (time.perf_counter() - started), 3),
                       expanded_states=None, peak_rss_mb=round(observed_peak / 2**20, 3),
                       allowed_states=allowed_count([r["domain"] for r in records], len(omega), 1),
                       finite_state_cap=cap, error=f"child exit {process.exitcode}")
    row["peak_rss_mb"] = max(row.get("peak_rss_mb") or 0, round(observed_peak / 2**20, 3))
    queue.close()
    return row


def summarize(rows, cap, limit_s, state_limit):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["method"])].append(row)
    out = []
    for (dataset, method), subset in sorted(grouped.items()):
        good = [r["worst_case_cost"] for r in subset if r["status"] == "completed"]
        failures = sum(r["status"] == "failed" for r in subset)
        cell = ("%.4f" % statistics.fmean(good) if len(good) == len(subset)
                else f"failed ({failures}/{len(subset)})" if failures
                else f"limit_exceeded ({len(good)}/{len(subset)})")
        out.append(dict(dataset=dataset, method=method, completed=len(good), total=len(subset),
                        mean_worst_cost=round(statistics.fmean(good), 4) if len(good) == len(subset) else None,
                        cell=cell,
                        finite_state_cap=cap, hard_time_limit_s=limit_s, state_limit=state_limit,
                        max_allowed_states=max(r.get("allowed_states", 0) for r in subset)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--audit-first-five", action="store_true")
    ap.add_argument("--parallel-smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--memory-limit-gib", type=float, default=4)
    ap.add_argument("--finite-cap", type=int, default=120000)
    ap.add_argument("--hard-seconds", type=float, default=60)
    ap.add_argument("--state-limit", type=int, default=2000000)
    args = ap.parse_args()
    batches = list(groups((8,)))
    if args.dry_run or args.audit_first_five or args.parallel_smoke:
        # Five batches from each dataset requested for initial computability audit.
        batches = [x for ds in ("hospital", "beers")
                   for x in [y for y in batches if y[0]["dataset"] == ds][:5]]
        if args.dry_run or args.parallel_smoke:
            methods = ("ig", "rbg", "rqdp")
            # Five actual method tasks, while counting all ten batch state spaces.
            jobs = [(m, o, r, method, args.finite_cap, args.hard_seconds, args.state_limit)
                    for (m, o, r), method in zip(batches[:5], methods + methods[:2])]
        else:
            jobs = [(m, o, r, "ig", args.finite_cap, args.hard_seconds, args.state_limit)
                    for m, o, r in batches]
    else:
        jobs = [(m, o, r, method, args.finite_cap, args.hard_seconds, args.state_limit)
                for m, o, r in batches for method in METHODS]
    output = (OUT / "dry_run" / "exp3" if args.dry_run else
              OUT / "dry_run" / "exp3_parallel" if args.parallel_smoke else
              OUT / "exp3_first_five" if args.audit_first_five else OUT)
    workers = 1 if args.dry_run or args.audit_first_five else args.workers
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with (output / "exp3_table3_audit_raw.jsonl").open("x", encoding="utf-8") as stream:
        if workers == 1:
            iterator = (isolated(job, args.hard_seconds, args.memory_limit_gib) for job in jobs)
            for row in iterator:
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(isolated, job, args.hard_seconds, args.memory_limit_gib)
                           for job in jobs]
                for future in as_completed(futures):
                    row = future.result()
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    if len(rows) % 100 == 0:
                        print(f"completed_rows={len(rows)}/{len(jobs)}", flush=True)
    write_csv(output / "exp3_table3_full.csv", summarize(rows, args.finite_cap,
                                                           args.hard_seconds, args.state_limit))
    counts = [(m["dataset"], m["kind"], m["group"], allowed_count([x["domain"] for x in r], len(o), 1))
              for m, o, r in batches]
    note = "# Table 3 computability\n\nOriginal condition: size 8, unit costs, r=1, half-count threshold; all complete batches. "
    note += f"Finite-state cap: {args.finite_cap}; hard limit: {args.hard_seconds}s; exact-state limit: {args.state_limit}.\n\n"
    note += "Per-batch admissible-state counts (first ten in dry run):\n\n" + "\n".join(map(str, counts[:10])) + "\n\n"
    note += "A table cell is numeric only if every planned task completed. Otherwise `limit_exceeded (completed/total)` is shown; no subset mean is substituted.\n"
    with (output / "exp3_computability_note.md").open("x", encoding="utf-8") as f:
        f.write(note)
    meta_dir = output if args.dry_run or args.audit_first_five or args.parallel_smoke else output / "exp3"
    write_meta(meta_dir / "run_meta.json", run_meta("exp3", workers, args.hard_seconds,
        args.state_limit, dict(dry_run=args.dry_run, jobs=len(jobs), finite_state_cap=args.finite_cap,
                               memory_limit_gib=args.memory_limit_gib,
                               rss_sampling_interval_ms=5)))
    print(json.dumps(dict(jobs=len(jobs), statuses={s: sum(r["status"] == s for r in rows)
                                              for s in sorted({r["status"] for r in rows})},
                          first_ten_counts=counts[:10]), indent=2))


if __name__ == "__main__":
    mp.freeze_support()
    main()
