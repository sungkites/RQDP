"""Re-run archived RBG conditions with the Stock full-feedback evaluator."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/stock_exp"))
from expS2_worst_cost import full_feedback_rbg_worst, ResidualBoundGreedy
from common import run_meta, selected_batches, task_key, write_meta
from bounded_task import run_isolated
from closeout_runtime import memory_cap

OUT = ROOT / "results/audit_rbg_full_feedback"
SOURCE_A = ROOT / "artifacts/v27/results/rbg_scaling.jsonl"
SOURCE_B = ROOT / "results/revision_exp/exp8_large_worst_raw.jsonl"
SOURCE_EXACT = ROOT / "results/revision_exp/exp2_relaxed_budget_raw.jsonl"
WORKERS = 8
SECONDS = 60
GIB = 4


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        return list(map(json.loads, source))


def key(meta, radius, cost):
    return f"{task_key(meta)}:r{radius}:{cost}"


def build_jobs(part):
    if part == "A":
        old = {key(row, row["radius"], "unit" if row["cost_regime"] == "unit" else "cost_h"): row
               for row in read_rows(SOURCE_A) if row["size"] == 8}
        assert len(old) == 600
        assert all(r["rqdp_status"] == "complete" for r in old.values())
        assert sum(r["rbg_worst_cost"] == r["rqdp_worst_cost"] for r in old.values()) == 586
    else:
        old = {r["task_id"]: r for r in read_rows(SOURCE_B)}
        assert len(old) == 275
        exact = {r["task_id"]: r for r in read_rows(SOURCE_EXACT)
                 if r["method"] == "rqdp" and r["r_set"] == 1 and r["cost_mode"] == "unit"}
        assert old.keys() == exact.keys() and all(r["status"] == "completed" for r in exact.values())
    seen = set()
    for meta, omega, records in selected_batches((8,) if part == "A" else (16, 24, 32)):
        domains = [r["domain"] for r in records]
        conditions = ((r, c) for r in (0, 1, 2) for c in ("unit", "cost_h")) if part == "A" else ((1, "unit"),)
        for radius, cost in conditions:
            identifier = key(meta, radius, cost)
            saved = old[identifier]
            assert saved["size"] == meta["size"] and saved["dataset"] == meta["dataset"]
            assert identifier not in seen
            seen.add(identifier)
            costs = [1 if cost == "unit" else row["cost_h"] for row in records]
            thresholds = [(len(records) + 1) // 2] * len(omega[0])
            assert thresholds == saved["thresholds"]
            optimum = saved["rqdp_worst_cost"] if part == "A" else exact[identifier]["worst_case_cost"]
            old_value = saved["rbg_worst_cost"] if part == "A" else saved.get("worst_case_cost")
            info = dict(audit=part, task_id=identifier, dataset=meta["dataset"], size=meta["size"],
                        batch=meta["group"], kind=meta["kind"], r_set=radius, cost_mode=cost,
                        thresholds=thresholds, rqdp_worst_cost=optimum, full_inspection_cost=sum(costs),
                        old_status="completed" if part == "A" else saved["status"],
                        old_worst_cost=old_value, status=None, full_worst_cost=None,
                        elapsed_ms=None, peak_rss_mb=None, full_states=None)
            yield info, domains, costs, omega
    assert seen == old.keys()


def evaluate(job):
    row, domains, costs, omega = job
    memory_cap(GIB)
    start = time.perf_counter_ns()
    engine = ResidualBoundGreedy(domains, costs, omega, row["thresholds"], row["r_set"])
    value, states = full_feedback_rbg_worst(engine, domains, costs)
    if not row["rqdp_worst_cost"] <= value <= row["full_inspection_cost"]:
        raise ValueError(f"{row['task_id']}: full-feedback value {value} outside certified bounds")
    return dict(status="completed", full_worst_cost=value, full_states=states,
                elapsed_ms=(time.perf_counter_ns() - start) / 1e6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("A", "B"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jobs = list(build_jobs(args.part))
    assert len(jobs) == (600 if args.part == "A" else 275)
    if args.dry_run:
        jobs = [next(job for job in jobs if job[0]["dataset"] == data)
                for data in ("flights", "assets", "hospital", "beers")]
    folder = OUT / ("dry_run" if args.dry_run else "formal") / args.part
    inputs = (SOURCE_A,) if args.part == "A" else (SOURCE_B, SOURCE_EXACT)
    meta = run_meta(f"RBG-full-feedback-{args.part}", WORKERS, SECONDS, None, dict(
        dry_run=args.dry_run, jobs=len(jobs), memory_limit_gib=GIB, rss_limiter="parent RSS monitor",
        address_space_limiter="RLIMIT_AS", evaluator="scripts/stock_exp/expS2_worst_cost.py::full_feedback_rbg_worst",
        archived_input_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}))
    write_meta(folder / "run_meta.json", meta)
    start = time.perf_counter()
    statuses = Counter()
    with (folder / "raw.jsonl").open("x", encoding="utf-8") as log:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            pending = [pool.submit(run_isolated, evaluate, job, job[0], SECONDS, GIB) for job in jobs]
            for i, future in enumerate(as_completed(pending), start=1):
                row = future.result()
                statuses[row["status"]] += 1
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                if i % 25 == 0:
                    print(f"{args.part} {i}/{len(jobs)} {dict(statuses)}", flush=True)
    print(dict(part=args.part, rows=len(jobs), statuses=dict(statuses),
               wall_seconds=round(time.perf_counter() - start, 3)), flush=True)
    if statuses["failed"]:
        raise SystemExit("unexpected worker failures; inspect the raw log")


if __name__ == "__main__":
    main()
