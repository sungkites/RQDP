"""Hard limits for one worker, with explicit process-exit handling."""

from __future__ import annotations

import multiprocessing as mp
import queue
import time

import psutil


def _child(worker, job, output):
    try:
        output.put(worker(job))
    except Exception as exc:
        output.put(dict(status="memory_limit" if isinstance(exc, MemoryError) else "failed",
                        error=repr(exc)))


def run_isolated(worker, job, fallback, hard_seconds, memory_limit_gib):
    context = mp.get_context("spawn")
    output = context.Queue()
    process = context.Process(target=_child, args=(worker, job, output))
    started = time.perf_counter()
    deadline = started + hard_seconds
    process.start()
    peak = 0
    limit = None
    try:
        monitor = psutil.Process(process.pid)
    except psutil.NoSuchProcess:
        monitor = None
    while process.exitcode is None:
        if monitor is not None:
            try:
                peak = max(peak, monitor.memory_info().rss)
            except psutil.NoSuchProcess:
                monitor = None
        if peak > memory_limit_gib * 2**30:
            limit = "memory_limit"
            break
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            limit = "timeout"
            break
        process.join(min(.025, remaining))
    if limit and process.exitcode is None:
        process.terminate()
        process.join(1)
        if process.exitcode is None:
            process.kill()
            process.join()
        result = {"status": limit, "error": "hard resource limit"}
    else:
        process.join()
        try:
            result = output.get(timeout=1)
        except queue.Empty:
            result = {"status": "failed", "error": f"child exit {process.exitcode} without result"}
    row = fallback | result
    if row.get("elapsed_ms") is None:
        row["elapsed_ms"] = round(1000 * (time.perf_counter() - started), 3)
    row["peak_rss_mb"] = max(row.get("peak_rss_mb") or 0, round(peak / 2**20, 3))
    output.close()
    process.close()
    return row
