"""Run one bounded research task in a separate process without losing limit rows."""
from __future__ import annotations

import multiprocessing as mp
import queue
import time

import psutil


def _child(worker, job, output):
    try:
        output.put(worker(job))
    except BaseException as error:
        output.put({"status": "memory_limit" if isinstance(error, MemoryError) else "failed",
                    "error": repr(error)})


def run_isolated(worker, job, fallback, hard_seconds=60, memory_limit_gib=4):
    context = mp.get_context("spawn")
    output = context.Queue()
    process = context.Process(target=_child, args=(worker, job, output))
    started = time.perf_counter()
    process.start()
    monitor = psutil.Process(process.pid)
    peak = 0
    limit = None
    while process.is_alive() and time.perf_counter() - started < hard_seconds:
        try:
            peak = max(peak, monitor.memory_info().rss)
            if peak > memory_limit_gib * 2**30:
                limit = "memory_limit"
                break
        except psutil.NoSuchProcess:
            break
        process.join(.05)
    if process.is_alive():
        process.terminate()
        process.join()
        result = {"status": limit or "timeout", "error": "hard resource limit"}
    else:
        try:
            result = output.get(timeout=1)
        except queue.Empty:
            result = {"status": "memory_limit" if process.exitcode else "failed",
                      "error": f"child exit {process.exitcode}"}
    elapsed_ms = round(1000 * (time.perf_counter() - started), 3)
    final = dict(fallback)
    final.update(result)
    if final.get("elapsed_ms") is None:
        final["elapsed_ms"] = elapsed_ms
    final["peak_rss_mb"] = max(final.get("peak_rss_mb") or 0,
                               round(peak / 2**20, 3))
    output.close()
    return final
