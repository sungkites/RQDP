"""Hospital finite-state baseline audit with a raised, explicitly logged cap."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import OUT, run_meta, write_csv, write_meta
from exp3_table3_audit import isolated, summarize
from workloads import groups

METHODS = ("ig", "ec2", "asr", "pairs", "minimax_rollout")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--finite-cap", type=int, default=3000000)
    parser.add_argument("--hard-seconds", type=float, default=120)
    parser.add_argument("--state-limit", type=int, default=2000000)
    parser.add_argument("--memory-limit-gib", type=float, default=16)
    args = parser.parse_args()
    batches = [(m, o, r) for m, o, r in groups((8,)) if m["dataset"] == "hospital"]
    assert len(batches) == 100
    if args.dry_run:
        # Three method tasks on one preselected batch check feasibility.
        jobs = [(batches[0][0], batches[0][1], batches[0][2], method,
                 args.finite_cap, args.hard_seconds, args.state_limit)
                for method in METHODS[:3]]
    else:
        jobs = [(m, o, r, method, args.finite_cap, args.hard_seconds, args.state_limit)
                for m, o, r in batches for method in METHODS]
    output = OUT / "exp3_hospital_extended" / ("dry_run" if args.dry_run else "formal")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    raw = output / "hospital_finite_raw.jsonl"
    with raw.open("x", encoding="utf-8") as stream:
        if args.dry_run:
            for job in jobs:
                row = isolated(job, args.hard_seconds, args.memory_limit_gib)
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                print(f'{row["method"]}: {row["status"]}, {row["elapsed_ms"]} ms, '
                      f'{row["peak_rss_mb"]} MiB', flush=True)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(isolated, job, args.hard_seconds,
                                           args.memory_limit_gib) for job in jobs]
                for future in as_completed(futures):
                    row = future.result()
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    if len(rows) % 20 == 0:
                        print(f"completed_rows={len(rows)}/{len(jobs)}", flush=True)
    write_csv(output / "hospital_finite_summary.csv",
              summarize(rows, args.finite_cap, args.hard_seconds, args.state_limit))
    write_meta(output / "run_meta.json", run_meta("hospital_extended", 1 if args.dry_run else args.workers,
        args.hard_seconds, args.state_limit,
        dict(dry_run=args.dry_run, jobs=len(jobs), finite_state_cap=args.finite_cap,
             memory_limit_gib=args.memory_limit_gib, rss_sampling_interval_ms=5)))
    print(json.dumps({"jobs": len(rows), "status": dict(__import__("collections").Counter(
        row["status"] for row in rows))}, indent=2))


if __name__ == "__main__":
    mp.freeze_support()
    main()
