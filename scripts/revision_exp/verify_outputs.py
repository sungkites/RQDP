"""Check completeness and cross-file consistency of the revision experiments."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from common import OUT


SPECS = {
    "exp1": ("exp1_r_mismatch_raw.jsonl", 2400, ("task_id", "method", "r_true", "r_set")),
    "exp2": ("exp2_relaxed_budget_raw.jsonl", 4950, ("task_id", "method")),
    "exp3": ("exp3_table3_audit_raw.jsonl", 3976, ("task_id", "method")),
    "exp4": ("exp4_full_rbg_raw.jsonl", 81, ("task_id",)),
}
REQUIRED = ("task_id", "dataset", "size", "method", "r_true", "r_set",
            "cost_mode", "status", "elapsed_ms", "expanded_states", "peak_rss_mb")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    checks = {}
    raw = {}
    base_commit = None
    for name, (filename, expected, key_fields) in SPECS.items():
        path = OUT / filename
        rows = read_jsonl(path)
        assert len(rows) == expected, (name, len(rows), expected)
        assert len({tuple(row[k] for k in key_fields) for row in rows}) == expected, name
        assert all(all(field in row for field in REQUIRED) for row in rows), name
        assert all(row["elapsed_ms"] is not None and row["peak_rss_mb"] is not None for row in rows), name
        meta = json.loads((OUT / name / "run_meta.json").read_text(encoding="utf-8"))
        assert meta["jobs"] == expected and meta["workers"] >= 1, name
        base_commit = base_commit or meta["git_commit"]
        assert meta["git_commit"] == base_commit, name
        raw[name] = rows
        checks[name] = {
            "rows": len(rows),
            "statuses": dict(sorted(Counter(row["status"] for row in rows).items())),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "workers": meta["workers"],
            "cpu_model": meta["cpu_model"],
        }

    a = raw["exp1"]
    assert all(row["classification"] == "all_correct"
               for row in a if row["r_set"] >= row["r_true"])
    assert all(row["injected_record_count"] == row["r_true"] for row in a)
    assert all(row["classification"] in ("all_correct", "violation_clean", "premature_wrong_answer") for row in a)
    checks["exp1"]["safe_case_wrong_answers"] = 0
    checks["exp1"]["underestimated_premature_wrong"] = sum(
        row["classification"] == "premature_wrong_answer" for row in a)

    b = raw["exp2"]
    per_task = defaultdict(set)
    for row in b:
        per_task[row["task_id"]].add(row["method"])
        assert row["reference_valid"] == (row["r_true"] <= row["r_set"])
    assert len(per_task) == 1650
    assert all(methods == {"static", "rqdp", "rbg"} for methods in per_task.values())
    with (OUT / "exp2_anytime_completion.csv").open(encoding="utf-8-sig", newline="") as f:
        completion = list(csv.DictReader(f))
    assert len(completion) == 36
    assert all(int(row["n_total"]) > 0 for row in completion)
    checks["exp2"]["paired_tasks"] = len(per_task)

    c = raw["exp3"]
    per_task = defaultdict(set)
    for row in c:
        per_task[row["task_id"]].add(row["method"])
    assert len(per_task) == 497
    assert all(len(methods) == 8 for methods in per_task.values())
    with (OUT / "exp3_table3_full.csv").open(encoding="utf-8-sig", newline="") as f:
        cells = list(csv.DictReader(f))
    assert len(cells) == 32
    assert all(int(cell["completed"]) <= int(cell["total"]) for cell in cells)
    checks["exp3"]["batch_count"] = len(per_task)

    d = raw["exp4"]
    assert all(row["status"] == "completed" and row["wrong_confirmed_answers"] == 0 for row in d)
    assert all(row["r_true"] <= row["r_set"] for row in d)
    assert all(row["reference_answers"] == row["confirmed_answers"] for row in d)
    assert len({(row["dataset"], row["threshold_mode"], row["r_set"]) for row in d}) == 27
    checks["exp4"]["confirmed_answer_errors"] = 0

    report = {"source_commit": base_commit, "checks": checks}
    path = OUT / "integrity_report.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
