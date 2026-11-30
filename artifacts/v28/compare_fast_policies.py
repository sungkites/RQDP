"""Matched first-action and reference-path comparison on preselected V27 batches.

Finite-state EC2/Pairs are evaluated only below a prespecified 120,000-state
cap. Excluded tasks remain in the output. No conclusions are drawn about an
implicit implementation of those published criteria.
"""

from __future__ import annotations

import itertools
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT
sys.path[:0] = [str(SOURCE / "src"), str(SOURCE / "artifacts" / "v27")]

from solver import Solver  # noqa: E402
from experiment_v27 import fixed_batches  # noqa: E402
from residual_bound_greedy import ResidualBoundGreedy  # noqa: E402

CAP = 120_000
OUT = Path(__file__).with_name("fast_policy_comparison.jsonl")


class BitCountSolver(Solver):
    def mass(self, state):
        return state.bit_count()


def admissible_count(domains, omega_size, radius):
    coefficients = [1] + [0] * radius
    for domain in domains:
        next_coefficients = [0] * (radius + 1)
        for used, count in enumerate(coefficients):
            next_coefficients[used] += count * len(domain)
            if used < radius:
                next_coefficients[used + 1] += count * (omega_size - len(domain))
        coefficients = next_coefficients
    return sum(coefficients)


def admissible_worlds(domains, omega_size, radius):
    choices = [tuple(domain) for domain in domains]
    complements = [tuple(set(range(omega_size)) - set(domain)) for domain in domains]
    for count in range(radius + 1):
        for omitted in itertools.combinations(range(len(domains)), count):
            omitted = set(omitted)
            pools = [complements[i] if i in omitted else choices[i] for i in range(len(domains))]
            yield from itertools.product(*pools)


def baseline_path(solver, truth, method):
    state = solver.full
    cost = 0
    while not solver.pure(state):
        action = solver.greedy(state, method)
        children = solver.parts(state, action)
        matching = [child for child in children if solver.worlds[(child & -child).bit_length() - 1][action] == truth[action]]
        assert len(matching) == 1
        state = matching[0]
        cost += solver.costs[action]
    return cost


def run():
    rows = []
    batches = [item for item in fixed_batches() if item[0]["size"] in (8, 16)]
    for index, (meta, omega, records) in enumerate(batches, 1):
        domains = [row["domain"] for row in records]
        truth = tuple(row["truth"] for row in records)
        costs = [1] * len(records)
        radius = 1
        thresholds = [(len(records) + 1) // 2] * len(omega[0])
        state_count = admissible_count(domains, len(omega), radius)
        row = dict(meta, allowed_states=state_count, state_cap=CAP)
        rbg_times = []
        for _ in range(3):
            start = time.perf_counter()
            rbg = ResidualBoundGreedy(domains, costs, omega, thresholds, radius)
            action = rbg.choose(rbg.start)
            rbg_times.append(time.perf_counter() - start)
        row["rbg_action"] = action
        row["rbg_first_seconds"] = statistics.median(rbg_times)
        if sum(o not in d for o, d in zip(truth, domains)) <= radius:
            row["rbg_reference_cost"] = rbg.reference_path(truth)["reference_cost"]
        if state_count > CAP:
            row["finite_status"] = "above_predeclared_cap"
        else:
            row["finite_status"] = "complete"
            results = {method: [] for method in ("ec2", "pairs")}
            model_times = []
            for repeat in range(3):
                start = time.perf_counter()
                worlds = tuple(admissible_worlds(domains, len(omega), radius))
                assert len(worlds) == state_count
                labels = tuple(tuple(int(sum(omega[outcome][j] for outcome in world) >= thresholds[j])
                                     for j in range(len(thresholds))) for world in worlds)
                model_times.append(time.perf_counter() - start)
                methods = ("ec2", "pairs") if repeat % 2 == 0 else ("pairs", "ec2")
                for method in methods:
                    start = time.perf_counter()
                    solver = BitCountSolver(worlds, labels, costs)
                    action = solver.greedy(solver.full, method)
                    results[method].append(time.perf_counter() - start)
                    if repeat == 0:
                        row[f"{method}_action"] = action
                        if "rbg_reference_cost" in row:
                            row[f"{method}_reference_cost"] = baseline_path(solver, truth, method)
            row["finite_model_seconds"] = statistics.median(model_times)
            for method, times in results.items():
                row[f"{method}_build_score_seconds"] = statistics.median(times)
                row[f"{method}_total_first_seconds"] = row["finite_model_seconds"] + row[f"{method}_build_score_seconds"]
        rows.append(row)
        with OUT.open("w", encoding="utf-8") as f:
            for item in rows:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        if index % 20 == 0:
            print(f"{index}/{len(batches)}", flush=True)
    print(f"Wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    run()

