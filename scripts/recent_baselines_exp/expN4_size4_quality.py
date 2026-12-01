"""Nine-policy reproduction of the size-four query quality protocol."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import multiprocessing as mp
from pathlib import Path
import statistics
import time

from expN1_nonuniform_worst import (
    AnytimeDominance, Dominance, Finite, FiniteSelection, OUT, REPO, ResidualBoundGreedy,
    allowed_worlds, status_from_exception, task_key, write_csv,
)
from closeout_runtime import TaskTimeout, deadline, memory_cap, metadata, peak_rss_mb, save_row
from metrics import certification_metrics, normalized_f1_cost_auc, query_metrics
from recent_policies import BoundSelection
from v16_experiments import real_quality_jobs, rqdp_trace

METHODS = ("ec2", "pairs", "rqdp", "rqdp_a", "rbg", "qgr_greedy", "asrn_greedy", "three_r", "mes_risk")
FINITE = ("ec2", "pairs", "qgr_greedy", "asrn_greedy")
STEM = "expN4_size4_quality"


def finite_path(engine, choose, truth):
    state = engine.full
    path = []
    while True:
        active_labels = [label for label, mask in engine.lm.items() if mask & state]
        first = active_labels[0]
        answers = tuple(a if all(label[j] == a for label in active_labels) else None
                        for j, a in enumerate(first))
        path.append(answers)
        if all(a is not None for a in answers):
            return path
        i = choose(state)
        children = engine.parts(state, i)
        state = next(child for child in children
                     if engine.worlds[next(engine.indices(child))][i] == truth[i])


def bound_path(engine, truth):
    state = engine.start
    path = []
    while True:
        answers = engine.answers(state)
        path.append(answers)
        i, queue = engine.choose(state)
        if i == -1:
            return path
        state = engine.transition(state, i, truth[i], queue)
        assert state is not None


def job_rows(job):
    meta, omega, records, threshold = job
    condition = f"{task_key(meta)}:k{threshold}:r1:unit"
    truth = tuple(r["truth"] for r in records)
    domains = [r["domain"] for r in records]
    radius = 1
    r_true = sum(o not in d for o, d in zip(truth, domains))
    thresholds = (threshold,) * len(omega[0])
    costs = [1] * 4
    reference = tuple(int(sum(omega[o][j] for o in truth) >= k)
                      for j, k in enumerate(thresholds))
    rows = []
    worlds = labels = None
    for method in METHODS:
        row = dict(task_id=f"{condition}:{method}", condition_id=condition, **meta, method=method,
                   threshold_mode=f"k{threshold}", threshold=threshold, thresholds=thresholds,
                   r_set=radius, r_true=r_true, cost_mode="unit", status=None,
                   elapsed_ms=None, peak_rss_mb=None, worst_cost=None, ref_cost=None,
                   verified_frac=None, wrong_answer=None, reference_answers=reference, path=None)
        started = time.perf_counter_ns()
        if r_true > radius:
            row["status"] = "model_violation"
        else:
            try:
                with deadline(60):
                    if method in FINITE:
                        if worlds is None:
                            worlds = tuple(allowed_worlds(domains, len(omega), radius))
                        if labels is None:
                            labels = tuple(tuple(int(sum(omega[o][j] for o in w) >= k)
                                                 for j, k in enumerate(thresholds)) for w in worlds)
                        if method in ("ec2", "pairs"):
                            engine = Finite(worlds, labels, costs)
                            path = finite_path(engine, lambda state: engine.action(state, method), truth)
                        else:
                            selection = FiniteSelection(worlds, labels, costs, method)
                            path = finite_path(selection.engine, selection.select, truth)
                    elif method in ("rqdp", "rqdp_a"):
                        cls = Dominance if method == "rqdp" else AnytimeDominance
                        path = rqdp_trace(cls(domains, costs, omega, thresholds, radius, time_limit=60), truth)
                    elif method == "rbg":
                        engine = ResidualBoundGreedy(domains, costs, omega, thresholds, radius)
                        traced = engine.reference_path(truth)
                        assert traced["status"] == "certified"
                        path = [a for _, a in traced["path"]]
                    else:
                        engine = BoundSelection(domains, costs, omega, thresholds, radius, method)
                        path = bound_path(engine, truth)
                path = [tuple(answers) for answers in path]
                wrong = {j for answers in path for j, (a, b) in enumerate(zip(answers, reference))
                         if a is not None and a != b}
                assert None not in path[-1]
                row.update(status="completed", path=path, wrong_answer=len(wrong),
                           ref_cost=len(path) - 1, verified_frac=(len(path) - 1) / 4)
            except TaskTimeout as exc:
                row.update(status="timeout", error=str(exc))
            except (MemoryError, RuntimeError) as exc:
                row.update(status=status_from_exception(exc), error=str(exc))
        row.update(elapsed_ms=(time.perf_counter_ns() - started) / 1e6, peak_rss_mb=peak_rss_mb())
        rows.append(row)
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["method"])].append(row)
    for (dataset, method), group in sorted(groups.items()):
        done = [r for r in group if r["status"] == "completed"]
        f1_points, cover_points = [], []
        if len(done) == len(group):
            reference = [a for row in done for a in row["reference_answers"]]
            for budget in range(5):
                answers = [a for row in done for a in row["path"][min(budget, row["ref_cost"])]]
                quality = query_metrics(reference, [int(a == 1) for a in answers])
                certificates = certification_metrics(reference, answers)
                f1_points.append((budget, quality["f1"]))
                cover_points.append((budget, certificates["coverage"]))
        yield dict(dataset=dataset, method=method, completed=len(done), total=len(group),
                   query_outputs=sum(len(r["reference_answers"]) for r in done),
                   f1_cost_auc=normalized_f1_cost_auc(f1_points, 4) if f1_points else None,
                   coverage_cost_auc=normalized_f1_cost_auc(cover_points, 4) if cover_points else None,
                   mean_ref_cost=statistics.fmean(r["ref_cost"] for r in done) if done else None,
                   wrong_answers=sum(r["wrong_answer"] for r in done))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jobs = list(real_quality_jobs())
    assert Counter(meta["dataset"] for meta, _, _, _ in jobs) == {
        "flights": 80, "assets": 1160, "hospital": 800, "beers": 1936}
    workers = 8
    output = OUT
    if args.dry_run:
        jobs = [next(job for job in jobs if job[0]["dataset"] == dataset and job[-1] == threshold)
                for dataset, threshold in zip(("flights", "assets", "hospital", "beers"), range(1, 5))]
        output = OUT / "dry_run" / "n4"
    meta_path = (output if args.dry_run else output / "n4") / "run_meta.json"
    metadata(meta_path, "n4", workers, 60, None,
             [Path(__file__).name, "recent_policies.py"],
             dry_run=args.dry_run, jobs=len(jobs) * len(METHODS), methods=METHODS,
             memory_limit_gib=4, memory_limit_kind="RLIMIT_AS per worker",
             deadline_kind="ITIMER_REAL per method-task",
             grid="all size-four batches crossed with common thresholds 1 through 4",
             quality_integration="dataset micro F1 and coverage at budgets 0 through 4, right-continuous step integral / 4")
    rows = []
    with (output / f"{STEM}_raw.jsonl").open("x", encoding="utf-8") as log, \
            mp.Pool(workers, initializer=memory_cap, initargs=(4,), maxtasksperchild=200) as pool:
        for index, batch in enumerate(pool.imap_unordered(job_rows, jobs), start=1):
            for row in batch:
                save_row(log, row)
            rows.extend(batch)
            if index % 500 == 0:
                log.flush()
                print(f"{index}/{len(jobs)} conditions", flush=True)
    write_csv(output / f"{STEM}_summary.csv", summarize(rows))
    print(Counter(row["status"] for row in rows))


if __name__ == "__main__":
    main()
