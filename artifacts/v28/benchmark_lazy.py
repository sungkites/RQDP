"""Predeclared all-batch size-eight comparison of residual normalization variants."""

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT
sys.path[:0] = [str(SOURCE / "src"), str(Path(__file__).resolve().parent)]

from dominance import Dominance  # noqa: E402
from lazy_dominance import LazyDominance  # noqa: E402
from workloads import groups  # noqa: E402

OUT = Path(__file__).with_name("lazy_comparison.jsonl")


def run():
    rows = []
    jobs = list(groups((8,)))
    for index, (meta, omega, records) in enumerate(jobs, 1):
        domains = [row["domain"] for row in records]
        costs = [1] * 8
        thresholds = [4] * len(omega[0])
        result = dict(meta)
        for repeat in range(3):
            variants = (("original", Dominance), ("lazy", LazyDominance))
            if repeat % 2:
                variants = variants[::-1]
            for name, cls in variants:
                start = time.perf_counter()
                solver = cls(domains, costs, omega, thresholds, 1, time_limit=5, limit=300000)
                value, _ = solver.plan(solver.start)
                seconds = time.perf_counter() - start
                result.setdefault(name + "_seconds", []).append(seconds)
                if name + "_value" in result:
                    assert result[name + "_value"] == value[0]
                result[name + "_value"] = value[0]
                result.setdefault(name + "_states", []).append(solver.expanded)
                result.setdefault(name + "_normalizations", []).append(solver.normalizations)
        assert result["original_value"] == result["lazy_value"]
        for name in ("original", "lazy"):
            result[name + "_median_seconds"] = statistics.median(result.pop(name + "_seconds"))
            result[name + "_states"] = statistics.median(result[name + "_states"])
            result[name + "_normalizations"] = statistics.median(result[name + "_normalizations"])
        rows.append(result)
        if index % 100 == 0:
            print(f"{index}/{len(jobs)}", flush=True)
    with OUT.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} comparisons")


if __name__ == "__main__":
    run()

