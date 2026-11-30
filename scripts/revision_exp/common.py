"""Shared, non-destructive logging and task helpers for revision experiments."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import threading
from pathlib import Path

import psutil

REPO = Path(__file__).resolve().parents[2]
RUN_SUBDIR = os.environ.get("RQDP_REVISION_RUN", "").strip()
if RUN_SUBDIR and (Path(RUN_SUBDIR).name != RUN_SUBDIR or RUN_SUBDIR in (".", "..")):
    raise ValueError("RQDP_REVISION_RUN must be one directory name")
OUT = REPO / "results" / "revision_exp" / RUN_SUBDIR
sys.path[:0] = [str(REPO / "src"), str(REPO / "artifacts" / "v27")]


def selected_batches(sizes=(8,)):
    from experiment_v27 import fixed_batches
    return [(m, o, r) for m, o, r in fixed_batches() if m["size"] in sizes]


def task_key(meta):
    return f'{meta["dataset"]}:{meta["kind"]}:n{meta["size"]}:g{meta["group"]}'


def seed_order(meta, suffix):
    return hashlib.sha256((task_key(meta) + ":" + suffix).encode()).hexdigest()


def git_commit():
    if (REPO / ".git").exists():
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    marker = REPO / ".revision_source_commit"
    if marker.exists():
        return marker.read_text(encoding="utf-8").strip()
    raise RuntimeError("Source commit is not identifiable")


def cpu_model():
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.uname().processor


def run_meta(exp, workers, time_limit, state_limit, extra=None):
    return {
        "experiment": exp,
        "git_commit": git_commit(),
        "cpu_model": cpu_model(),
        "logical_cpus": psutil.cpu_count(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "workers": workers,
        "time_limit_seconds": time_limit,
        "state_limit": state_limit,
        "memory_total_gib": round(psutil.virtual_memory().total / 2**30, 3),
        "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        **(extra or {}),
    }


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def write_meta(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def peak_rss_mb():
    info = psutil.Process(os.getpid()).memory_info()
    return round(getattr(info, "peak_wset", info.rss) / 2**20, 3)


class TaskRSS:
    """Sample process RSS during one task; sampling interval is recorded in metadata."""
    def __init__(self, interval=0.005):
        self.interval = interval
        self.process = psutil.Process(os.getpid())
        self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop.wait(self.interval):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)

    @property
    def mb(self):
        return round(self.peak / 2**20, 3)


def status_from_exception(exc):
    msg = str(exc).lower()
    if "state limit" in msg or "call limit" in msg or "node limit" in msg:
        return "state_limit"
    if "time limit" in msg:
        return "timeout"
    if isinstance(exc, MemoryError):
        return "memory_limit"
    raise exc


def base_row(meta, method, r_true, r_set, cost_mode="unit"):
    return dict(task_id=task_key(meta), dataset=meta["dataset"], size=meta["size"],
                method=method, r_true=r_true, r_set=r_set, cost_mode=cost_mode,
                status=None, elapsed_ms=None, expanded_states=None, peak_rss_mb=None)
