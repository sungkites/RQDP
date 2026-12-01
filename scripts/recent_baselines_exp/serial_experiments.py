"""Single-worker measurements for N2 and N3."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

from expN1_nonuniform_worst import (
    OUT, REPO, Finite, FiniteSelection, ResidualBoundGreedy, allowed_count,
    allowed_worlds, run_meta, selected_batches, status_from_exception, task_key,
    write_csv, write_meta,
)
from common import TaskRSS
from exp4_full_rbg import full_data, query_thresholds
from recent_policies import BoundSelection

CAP = 120_000
FINITE_METHODS = ("qgr_greedy", "asrn_greedy", "ec2", "pairs")
SCALABLE = ("three_r", "mes_risk", "rbg")
N2A_METHODS = FINITE_METHODS + SCALABLE
STEMS = {"n2a": "expN2_latency", "n2b": "expN2_scale_cost", "n3": "expN3_full_dataset"}


def workloads(part):
    if part == "n3":
        for dataset in ("assets", "hospital", "beers"):
            omega, records = full_data(dataset)
            modes = ("unit", "cost_h") if all("cost_h" in r for r in records) else ("unit",)
            for mode in ("low", "near", "high"):
                thresholds, positives = query_thresholds(omega, records, mode)
                for radius in (0, 1, 2):
                    for cost_mode in modes:
                        yield f"{dataset}:full", dataset, omega, records, mode, thresholds, radius, cost_mode, positives
    else:
        sizes = (8, 16) if part == "n2a" else (16, 24, 32)
        for meta, omega, records in selected_batches(sizes):
            thresholds = [(len(records) + 1) // 2] * len(omega[0])
            yield (task_key(meta), meta["dataset"], omega, records, "half", thresholds, 1,
                   "unit" if part == "n2a" else "cost_h", None)


def reference_path(engine, truth, method, first_choice, first_choice_ms):
    if method == "rbg":
        counts, known, remaining_radius = engine.start
        state = (counts, known, remaining_radius)
        indices = defaultdict(int)
        for i, typ in enumerate(engine.record_types):
            indices[typ] |= 1 << i
    else:
        state = engine.start
    paid = inspected = 0
    steps = []
    while True:
        if method == "rbg":
            answers = tuple(1 if lo >= k else 0 if hi < k else None
                            for (lo, hi), k in zip(engine.bounds(state), engine.k))
        else:
            answers = engine.answers(state)
        if all(answer is not None for answer in answers):
            return "completed", paid, inspected, answers, steps
        if inspected == 0:
            action = first_choice
            steps.append(first_choice_ms)
        else:
            tick = time.perf_counter_ns()
            action = engine.choose(state)
            steps.append((time.perf_counter_ns() - tick) / 1e6)
        if method == "rbg":
            canonical = engine.normalize(state)
            active = tuple(j for j, z in enumerate(canonical[1]) if z >= 0)
            signature = engine.signature(action, active, canonical[2] > 0)
            matches = [mask & -mask for typ, mask in indices.items() if mask and
                       engine.signature(typ, active, canonical[2] > 0) == signature]
            lowest = min(matches)
            i = lowest.bit_length() - 1
            typ = engine.record_types[i]
            outcome = truth[i]
            extra = int(outcome not in engine.types[typ][0])
            cost = engine.types[typ][1]
            counts, known, radius = state
            if extra > radius:
                next_state = None
            else:
                new_counts = list(counts)
                new_counts[typ] -= 1
                indices[typ] ^= lowest
                next_state = (tuple(new_counts),
                              tuple(min(k, z + v) for k, z, v in zip(engine.k, known, engine.omega[outcome])),
                              radius - extra)
        else:
            i, queue = action
            cost = engine.costs[i]
            next_state = engine.transition(state, i, truth[i], queue)
        if next_state is None:
            return "model_violation", paid + cost, inspected + 1, answers, steps
        state = next_state
        paid += cost
        inspected += 1


def run_one(part, workload, method, repeat, optimized=False):
    key, dataset, omega, records, mode, thresholds, radius, cost_mode, positives = workload
    condition = f"{key}:{mode}:r{radius}:{cost_mode}"
    domains = [tuple(r["domain"]) for r in records]
    truth = [r["truth"] for r in records]
    costs = [r["cost_h"] if cost_mode == "cost_h" else 1 for r in records]
    expected = tuple(int(sum(omega[o][j] for o in truth) >= k)
                     for j, k in enumerate(thresholds))
    row = dict(task_id=f"{condition}:{method}:rep{repeat}", condition_id=condition,
               batch_key=key, dataset=dataset, size=len(records), method=method,
               repeat=repeat, cost_mode=cost_mode, threshold_mode=mode, r_set=radius,
               r_true=sum(o not in d for o, d in zip(truth, domains)), thresholds=thresholds,
               reference_positive_counts=positives, status=None, elapsed_ms=None,
               worst_cost=None, ref_cost=None, verified_frac=None, wrong_answer=None,
               peak_rss_mb=None, allowed_states=None, first_action_ms=None,
               selector_first_ms=None, median_step_ms=None, first_action=None,
               queries_confirmed=None, reference_answers=expected, confirmed_answers=None)
    if part == "n2a":
        row["allowed_states"] = allowed_count(domains, len(omega), radius)
    gc.collect()
    with TaskRSS() as rss:
        start = time.perf_counter_ns()
        try:
            if method in FINITE_METHODS:
                if row["allowed_states"] > CAP:
                    row["status"] = "state_limit"
                else:
                    worlds = tuple(allowed_worlds(domains, len(omega), radius))
                    assert len(worlds) == row["allowed_states"]
                    labels = tuple(tuple(int(sum(omega[o][j] for o in world) >= k)
                                         for j, k in enumerate(thresholds)) for world in worlds)
                    if method in ("ec2", "pairs"):
                        engine = Finite(worlds, labels, costs)
                    else:
                        engine = FiniteSelection(worlds, labels, costs, method)
                    select_start = time.perf_counter_ns()
                    if method in ("ec2", "pairs"):
                        action = -1 if engine.pure(engine.full) else engine.action(engine.full, method)
                    else:
                        action = engine.first_action()
                    end_first = time.perf_counter_ns()
                    row.update(status="completed", first_action=action,
                               first_action_ms=(end_first - start) / 1e6,
                               selector_first_ms=(end_first - select_start) / 1e6)
            else:
                if method == "rbg":
                    engine = ResidualBoundGreedy(domains, costs, omega, thresholds, radius)
                else:
                    cls = BoundSelection
                    if optimized:
                        from optimized_bounds import IncrementalBoundSelection
                        cls = IncrementalBoundSelection
                    engine = cls(domains, costs, omega, thresholds, radius, method)
                select_start = time.perf_counter_ns()
                action = engine.choose(engine.start)
                end_first = time.perf_counter_ns()
                index = action if method == "rbg" else action[0]
                row.update(status="completed", first_action=index,
                           first_action_ms=(end_first - start) / 1e6,
                           selector_first_ms=(end_first - select_start) / 1e6)
                if part != "n2a":
                    status, paid, inspected, answers, steps = reference_path(
                        engine, truth, method, action, row["selector_first_ms"])
                    row.update(status=status, ref_cost=paid, verified_frac=inspected / len(records),
                               wrong_answer=sum(a is not None and a != b for a, b in zip(answers, expected)),
                               confirmed_answers=answers,
                               queries_confirmed=sum(a is not None for a in answers),
                               median_step_ms=statistics.median(steps) if steps else None)
        except (RuntimeError, MemoryError) as exc:
            row.update(status=status_from_exception(exc), error=str(exc))
        row["elapsed_ms"] = (time.perf_counter_ns() - start) / 1e6
    row["peak_rss_mb"] = rss.mb
    return row


def e2_reference():
    path = REPO / "results" / "revision_exp" / "exp2_relaxed_budget_raw.jsonl"
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    return {r["task_id"]: r for r in rows if r["method"] == "rqdp" and
            r["status"] == "completed" and r["reference_path_status"] == "certified" and
            r["r_set"] == 1 and r["cost_mode"] == "heterogeneous"}


def median(values):
    return round(statistics.median(values), 6) if values else None


def mean(values):
    return round(statistics.fmean(values), 6) if values else None


def summarize(rows, part):
    repeats = defaultdict(list)
    for row in rows:
        repeats[(row["condition_id"], row["method"])].append(row)
    groups = defaultdict(list)
    for (condition, method), trials in repeats.items():
        first = trials[0]
        keys = (first["dataset"], first["size"], method)
        if part == "n3":
            keys += (first["threshold_mode"], first["r_set"], first["cost_mode"])
        completed = len(trials) == 3 and all(r["status"] == "completed" for r in trials)
        if completed:
            for field in ("ref_cost", "verified_frac", "wrong_answer", "first_action", "confirmed_answers"):
                if any(r[field] != first[field] for r in trials):
                    raise ValueError(f"Nondeterministic {field} for {condition} {method}")
        values = ({field: median([r[field] for r in trials if r[field] is not None])
                   for field in ("first_action_ms", "selector_first_ms", "median_step_ms")}
                  | {field: first[field] for field in ("ref_cost", "verified_frac", "wrong_answer")}
                  if completed else None)
        groups[keys].append((condition, first, trials, values))
    lookup = {(condition, method): values
              for keys, group in groups.items() for condition, _, _, values in group
              for method in (keys[2],)}
    e2 = e2_reference() if part == "n2b" else {}
    for (dataset, size, method, *extra), group in sorted(groups.items()):
        valid = [(cid, first, vals) for cid, first, _, vals in group if vals is not None]
        eligible = [(cid, first, vals) for cid, first, vals in valid if
                    first["allowed_states"] is None or first["allowed_states"] <= CAP]
        status_counts = Counter(r["status"] for _, _, trials, _ in group for r in trials)
        output = dict(dataset=dataset, size=size, method=method, completed_batches=len(valid),
                      total_batches=len(group), completed_runs=status_counts["completed"],
                      total_runs=sum(status_counts.values()), state_limit_runs=status_counts["state_limit"],
                      timeout_runs=status_counts["timeout"], memory_limit_runs=status_counts["memory_limit"],
                      median_first_action_ms=median([v["first_action_ms"] for _, _, v in valid]),
                      median_selector_first_ms=median([v["selector_first_ms"] for _, _, v in valid]))
        if part == "n2a":
            output.update(finite_eligible_paired_batches=len(eligible),
                          median_first_ms_finite_eligible=median([v["first_action_ms"] for _, _, v in eligible]))
        elif part == "n2b":
            rbg_deltas, rqdp_pairs = [], []
            for cid, first, values in valid:
                rbg = lookup.get((cid, "rbg"))
                if rbg is not None:
                    rbg_deltas.append(values["ref_cost"] - rbg["ref_cost"])
                exact = e2.get(f'{first["batch_key"]}:r1:heterogeneous')
                if exact:
                    rqdp_pairs.append((values["ref_cost"], exact["reference_path_cost"]))
            output.update(mean_ref_cost=mean([v["ref_cost"] for _, _, v in valid]),
                          paired_rbg=len(rbg_deltas), mean_cost_minus_rbg=mean(rbg_deltas),
                          paired_e2_rqdp=len(rqdp_pairs),
                          mean_method_cost_on_rqdp_pairs=mean([a for a, _ in rqdp_pairs]),
                          mean_e2_rqdp_cost_on_pairs=mean([b for _, b in rqdp_pairs]),
                          mean_cost_minus_e2_rqdp=mean([a - b for a, b in rqdp_pairs]))
        else:
            mode, radius, cost_mode = extra
            first = group[0][1]
            answers = sum(r["queries_confirmed"] or 0 for _, _, trials, _ in group for r in trials)
            wrong = sum(r["wrong_answer"] or 0 for _, _, trials, _ in group for r in trials)
            output.update(threshold_mode=mode, r_set=radius, cost_mode=cost_mode,
                          thresholds=json.dumps(first["thresholds"]),
                          reference_positive_counts=json.dumps(first["reference_positive_counts"]),
                          median_step_ms=median([v["median_step_ms"] for _, _, v in valid
                                                 if v["median_step_ms"] is not None]),
                          verified_pct=mean([100 * v["verified_frac"] for _, _, v in valid]),
                          ref_cost=mean([v["ref_cost"] for _, _, v in valid]),
                          confirmed_answers=answers, wrong_answers=wrong,
                          answer_accuracy_pct=100 * (answers - wrong) / answers if answers else None)
        yield output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=STEMS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--beers-precheck", action="store_true")
    parser.add_argument("--optimized", action="store_true")
    args = parser.parse_args()
    part = args.part
    batches = list(workloads(part))
    methods = N2A_METHODS if part == "n2a" else SCALABLE
    if args.beers_precheck:
        assert part == "n3" and args.dry_run
        batches = [w for w in batches if (w[1], w[4], w[6], w[7]) == ("beers", "high", 2, "cost_h")]
        assert len(batches) == 1
        methods = ("three_r", "mes_risk")
        repeat_count = 1
        subdir = "n3_optimized_precheck" if args.optimized else "n3_beers_precheck"
    else:
        repeat_count = 3
        subdir = part
        if args.dry_run:
            if part == "n3":
                batches = [w for w in batches if (w[4], w[6], w[7]) == ("high", 2, "cost_h")]
            else:
                batches = [next(w for w in batches if w[1] == dataset)
                           for dataset in ("flights", "assets", "hospital", "beers")]
    output = OUT / "dry_run" / subdir if args.dry_run else OUT
    stem = STEMS[part]
    sources = [Path(__file__), Path(__file__).with_name("recent_policies.py")]
    if args.optimized:
        sources.append(Path(__file__).with_name("optimized_bounds.py"))
    metadata = run_meta(part, 1, None, CAP if part == "n2a" else None,
                        dict(batch_conditions=len(batches), methods=methods, dry_run=args.dry_run,
                             cost_modes=sorted({w[7] for w in batches}), repeats=repeat_count,
                             jobs=len(batches) * len(methods) * repeat_count,
                             finite_state_cap=CAP if part == "n2a" else None,
                             first_action_clock="model construction (including world enumeration if applicable) and first action",
                             latency_aggregation="per-batch median of 3, then median across batches",
                             optimized_bound_selection=args.optimized,
                             source_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                            for path in sources}))
    write_meta((output if args.dry_run else output / part) / "run_meta.json", metadata)
    rows = []
    with (output / f"{stem}_raw.jsonl").open("x", encoding="utf-8") as log:
        for position, batch in enumerate(batches):
            for repeat in range(repeat_count):
                order = methods if (position + repeat) % 2 == 0 else methods[::-1]
                offset = (position + repeat // 2) % len(order)
                for method in order[offset:] + order[:offset]:
                    row = run_one(part, batch, method, repeat, args.optimized)
                    rows.append(row)
                    log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    log.flush()
                    if args.beers_precheck:
                        print(method, row["elapsed_ms"], row["ref_cost"], row["wrong_answer"], flush=True)
            if (position + 1) % 20 == 0:
                print(f"{position + 1}/{len(batches)} conditions", flush=True)
    if not args.beers_precheck:
        write_csv(output / f"{stem}_summary.csv", summarize(rows, part))
    print(json.dumps({"rows": len(rows), "statuses": Counter(r["status"] for r in rows)}))


if __name__ == "__main__":
    main()
