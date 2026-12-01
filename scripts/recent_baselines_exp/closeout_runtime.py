"""Process bounds and portable metadata for the Xeon closeout experiments."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path

from expN1_nonuniform_worst import run_meta, write_meta


class TaskTimeout(RuntimeError):
    pass


def _alarm(signum, frame):
    raise TaskTimeout("hard task deadline")


@contextmanager
def deadline(seconds):
    import signal

    former = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, former)


def memory_cap(gib):
    import resource

    cap = gib * 2**30
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


def peak_rss_mb():
    import resource

    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 6)


def metadata(path, part, workers, seconds, states, sources, **details):
    script_dir = Path(__file__).resolve().parent
    extra = dict(
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        peak_rss_scope="Linux process high-water RSS, cumulative within each worker",
        source_sha256={name: hashlib.sha256((script_dir / name).read_bytes()).hexdigest()
                       for name in [Path(__file__).name, *sources]},
        **details,
    )
    write_meta(path, run_meta(part, workers, seconds, states, extra))


def save_row(stream, row):
    stream.write(json.dumps(row, allow_nan=False) + "\n")
