"""Paired RBG action-selection controls on fixed heterogeneous-cost batches."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import defaultdict

from common import OUT, TaskRSS, base_row, run_meta, selected_batches, task_key, write_csv, write_meta
from residual_bound_greedy import ResidualBoundGreedy

METHODS = ("rbg", "cheapest_first", "feedback_diversity")


class ControlPolicy(ResidualBoundGreedy):
    def __init__(self, domains, costs, omega, thresholds, radius, policy):
        self.policy = policy
        super().__init__(domains, costs, omega, thresholds, radius)

    def _choose(self, state):
        if self.policy == "rbg":
            return super()._choose(state)
        canonical = self.normalize(state)
        choices = [typ for typ, count in enumerate(canonical[0]) if count]
        if not choices:
            return -1
        if self.policy == "cheapest_first":
            return min(choices, key=lambda typ: (self.types[typ][1], typ))
        if self.policy == "feedback_diversity":
            return max(choices, key=lambda typ: (
                len(self.children(canonical, typ)) / self.types[typ][1],
                -self.types[typ][1], -typ))
        raise ValueError(self.policy)


def run_one(meta, omega, records, method, repeat):
    domains = [record["domain"] for record in records]
    truth = [record["truth"] for record in records]
    costs = [record["cost_h"] for record in records]
    radius = 1
    thresholds = [(len(records) + 1) // 2] * len(omega[0])
    actual = tuple(int(sum(omega[value][j] for value in truth) >= thresholds[j])
                   for j in range(len(thresholds)))
    r_true = sum(value not in domain for value, domain in zip(truth, domains))
    row = base_row(meta, method, r_true, radius, "heterogeneous")
    row["task_id"] += ":r1:heterogeneous"
    row.update(repeat=repeat, reference_valid=r_true <= radius,
               thresholds=thresholds, true_answers=actual)
    started = time.perf_counter()
    engine = None
    with TaskRSS() as monitor:
        try:
            engine = ControlPolicy(domains, costs, omega, thresholds, radius, method)
            row["first_action"] = engine.choose(engine.start)
            row["first_action_ms"] = round(1000 * (time.perf_counter() - started), 4)
            if row["reference_valid"]:
                path = engine.reference_path(truth)
                row["status"] = "completed" if path["status"] == "certified" else "model_violation"
                row["reference_path_status"] = path["status"]
                if path["status"] == "certified":
                    row["reference_path_cost"] = path["reference_cost"]
                    row["confirmed_answers"] = path["answer"]
                    row["wrong_confirmed_answers"] = sum(a != b for a, b in zip(path["answer"], actual))
            else:
                row["status"] = "model_violation"
                row["reference_path_status"] = "outside_model"
        except MemoryError as exc:
            row["status"] = "memory_limit"
            row["error"] = str(exc)
        except RuntimeError as exc:
            row["status"] = "timeout" if "time limit" in str(exc).lower() else "failed"
            row["error"] = str(exc)
        row["expanded_states"] = engine.expanded if engine is not None else 0
        row["elapsed_ms"] = round(1000 * (time.perf_counter() - started), 3)
    row["peak_rss_mb"] = monitor.mb
    return row


def percentile(values, fraction):
    values = sorted(values)
    return values[min(len(values) - 1, int((len(values) - 1) * fraction + 0.5))]


def mean_interval(values, seed, repeats=2000):
    if not values:
        return None, None
    generator = random.Random(seed)
    n = len(values)
    samples = [statistics.fmean(values[generator.randrange(n)] for _ in range(n))
               for _ in range(repeats)]
    return round(percentile(samples, .025), 4), round(percentile(samples, .975), 4)


def summarize(rows):
    by_task = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["dataset"], row["size"], row["task_id"])
        by_task[key][row["method"]].append(row)
    by_cell = defaultdict(list)
    for (dataset, size, _), methods in by_task.items():
        assert set(methods) == set(METHODS)
        assert all(len(items) == 3 for items in methods.values())
        for method, items in methods.items():
            assert len({item.get("reference_path_cost") for item in items}) == 1
        by_cell[(dataset, size)].append(methods)
    out = []
    for (dataset, size), tasks in sorted(by_cell.items()):
        for method in METHODS:
            valid = [methods for methods in tasks
                     if methods[method][0]["status"] == "completed"
                     and methods["rbg"][0]["status"] == "completed"]
            gaps = [methods[method][0]["reference_path_cost"] - methods["rbg"][0]["reference_path_cost"]
                    for methods in valid]
            latencies = [statistics.median(item["first_action_ms"] for item in methods[method])
                         for methods in tasks]
            interval = mean_interval(gaps, 20261130 + size + sum(map(ord, dataset + method)))
            out.append(dict(dataset=dataset, size=size, method=method,
                            n_tasks=len(tasks), n_paired=len(valid),
                            completed=sum(methods[method][0]["status"] == "completed" for methods in tasks),
                            mean_reference_path_cost=round(statistics.fmean(
                                methods[method][0]["reference_path_cost"] for methods in valid), 4) if valid else None,
                            mean_control_minus_rbg_cost=round(statistics.fmean(gaps), 4) if gaps else None,
                            bootstrap_95_low=interval[0], bootstrap_95_high=interval[1],
                            rbg_wins=sum(gap > 0 for gap in gaps),
                            ties=sum(gap == 0 for gap in gaps),
                            rbg_losses=sum(gap < 0 for gap in gaps),
                            median_first_action_ms=round(statistics.median(latencies), 4),
                            max_wrong_confirmed_answers=max(
                                item.get("wrong_confirmed_answers", 0)
                                for methods in tasks for item in methods[method])))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    batches = selected_batches((16, 24, 32))
    jobs = []
    for meta, omega, records in batches:
        for repeat in range(3):
            order = METHODS[repeat:] + METHODS[:repeat]
            jobs.extend((meta, omega, records, method, repeat) for method in order)
    if args.dry_run:
        chosen = [next((meta, omega, records) for meta, omega, records in batches
                       if meta["dataset"] == dataset and meta["size"] == size)
                  for dataset, size in (("flights", 16), ("assets", 24),
                                        ("hospital", 32), ("beers", 16))]
        jobs = [(meta, omega, records, METHODS[i % 3], 0)
                for i, (meta, omega, records) in enumerate(chosen)]
    output = OUT / "dry_run" / "exp6" if args.dry_run else OUT
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with (output / "exp6_scalable_policies_raw.jsonl").open("x", encoding="utf-8") as stream:
        for position, job in enumerate(jobs, 1):
            row = run_one(*job)
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            if position % 300 == 0:
                print(f"completed_rows={position}/{len(jobs)}", flush=True)
    if not args.dry_run:
        write_csv(output / "exp6_scalable_policies_summary.csv", summarize(rows))
    write_meta(output / "run_meta.json" if args.dry_run else output / "exp6" / "run_meta.json",
               run_meta("exp6", 1, None, None,
                        dict(dry_run=args.dry_run, jobs=len(jobs), repeats=3,
                             fixed_radius=1, cost_mode="heterogeneous",
                             threshold="half count", rss_sampling_interval_ms=5,
                             bootstrap_repetitions=2000, bootstrap_unit="fixed batch within dataset and size")))
    print(json.dumps(dict(jobs=len(rows), statuses=dict(__import__("collections").Counter(
        row["status"] for row in rows))), indent=2))


if __name__ == "__main__":
    main()
