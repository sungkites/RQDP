"""Audit the fixed extension runs without changing their raw outputs."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict

from common import OUT


REQUIRED = ("task_id", "dataset", "size", "method", "r_true", "r_set",
            "cost_mode", "status", "elapsed_ms", "expanded_states", "peak_rss_mb")
SPECS = {
    "exp5": ("exp5_residual_raw.jsonl", 1650, ("task_id",)),
    "exp6": ("exp6_scalable_policies_raw.jsonl", 2475, ("task_id", "method", "repeat")),
    "exp7": ("exp7_thresholds_raw.jsonl", 1000, ("task_id", "method")),
    "exp8": ("exp8_large_worst_raw.jsonl", 275, ("task_id",)),
}


def read_jsonl(filename):
    return [json.loads(line) for line in (OUT / filename).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main():
    rows_by_exp = {}
    checks = {}
    source_commit = None
    for name, (filename, expected, key_fields) in SPECS.items():
        path = OUT / filename
        rows = read_jsonl(filename)
        meta = json.loads((OUT / name / "run_meta.json").read_text(encoding="utf-8"))
        assert len(rows) == expected == meta["jobs"], (name, len(rows), meta["jobs"])
        assert len({tuple(row[field] for field in key_fields) for row in rows}) == expected, name
        assert all(all(field in row for field in REQUIRED) for row in rows), name
        assert all(row["elapsed_ms"] is not None and row["peak_rss_mb"] is not None for row in rows), name
        source_commit = source_commit or meta["git_commit"]
        assert meta["git_commit"] == source_commit, name
        rows_by_exp[name] = rows
        checks[name] = dict(rows=len(rows),
                            statuses=dict(sorted(Counter(row["status"] for row in rows).items())),
                            workers=meta["workers"], cpu_model=meta["cpu_model"],
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    prior = read_jsonl("exp2_relaxed_budget_raw.jsonl")
    exact = {row["task_id"]: row for row in prior if row["method"] == "rqdp"}
    static = {row["task_id"]: row for row in prior if row["method"] == "static"}
    assert len(exact) == len(static) == 1650
    for row in rows_by_exp["exp5"]:
        assert row["task_id"] in exact
        assert row["reference_valid"] == (row["r_true"] <= row["r_set"])
        for comparator in (exact[row["task_id"]], static[row["task_id"]]):
            if row["status"] == comparator["status"] == "completed":
                assert row["worst_case_cost"] == comparator["worst_case_cost"], row["task_id"]

    per_task = defaultdict(lambda: defaultdict(list))
    for row in rows_by_exp["exp6"]:
        per_task[row["task_id"]][row["method"]].append(row)
        if row["reference_valid"] and row["status"] == "completed":
            assert row["wrong_confirmed_answers"] == 0, row["task_id"]
    assert len(per_task) == 275
    for methods in per_task.values():
        assert set(methods) == {"rbg", "cheapest_first", "feedback_diversity"}
        for items in methods.values():
            assert {item["repeat"] for item in items} == {0, 1, 2}
            assert len({item.get("reference_path_cost") for item in items}) == 1
    checks["exp6"]["paired_batch_conditions"] = len(per_task)

    by_threshold_task = defaultdict(dict)
    for row in rows_by_exp["exp7"]:
        by_threshold_task[row["task_id"]][row["method"]] = row
        if row["reference_valid"] and row["status"] == "completed":
            assert row["wrong_confirmed_answers"] == 0, row["task_id"]
    assert len(by_threshold_task) == 500
    for methods in by_threshold_task.values():
        assert set(methods) == {"rqdp", "rbg"}
        if all(row["status"] == "completed" for row in methods.values()):
            assert methods["rbg"]["worst_case_cost"] >= methods["rqdp"]["worst_case_cost"]
    checks["exp7"]["threshold_task_conditions"] = len(by_threshold_task)

    paired = 0
    for row in rows_by_exp["exp8"]:
        assert row["task_id"] in exact and row["r_set"] == 1 and row["cost_mode"] == "unit"
        ref = exact[row["task_id"]]
        if row["status"] == ref["status"] == "completed":
            assert row["worst_case_cost"] >= ref["worst_case_cost"], row["task_id"]
            paired += 1
    checks["exp8"]["paired_exact_conditions"] = paired

    report = dict(source_commit=source_commit, checks=checks)
    target = OUT / "extension_integrity.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
