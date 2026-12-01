"""Frozen Stock record panels, projections, and shared solver settings."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "data" / "stock"
OUT = ROOT / "results" / "stock_exp"
sys.path[:0] = [str(ROOT / p) for p in ("scripts/revision_exp", "scripts/recent_baselines_exp",
                                        "src", "artifacts/v27")]

from common import run_meta, status_from_exception, write_csv, write_meta

TIME = 60
MEM_GIB = 4
STATES = 2_000_000
FINITE_CAP = 120_000
WORKERS = 8
PANEL = "nasdaq_held_out"
PILOT_INDICES = (0, 10, 20, 30, 40)


def panel_file(panel):
    return DATA / f"stock_{panel}_predicates.json"


def batches(size, panel=PANEL):
    raw = json.loads(panel_file(panel).read_text(encoding="utf-8"))
    omega = tuple(tuple(o) for o in raw["omega"])
    records = raw["collections"][0]["records"]
    for i in range(len(records) // size):
        yield i, omega, records[i * size:(i + 1) * size]


def project(omega, records, dimensions):
    vectors = [tuple(o[:dimensions]) for o in omega]
    universe = tuple(sorted(set(vectors)))
    index = [universe.index(v) for v in vectors]
    return universe, [dict(domain=sorted({index[i] for i in r["domain"]}),
                           truth=index[r["truth"]], cost_h=r["cost_h"]) for r in records]


def base_row(index, omega, records, panel, method, radius, cost_mode, threshold_mode, repeat):
    batch = f"{panel}:stock:n{len(records)}:g{index}"
    condition = f"{batch}:j{len(omega[0])}:{threshold_mode}:r{radius}:{cost_mode}"
    return dict(task_id=f"{condition}:{method}:rep{repeat}", condition_id=condition,
                batch_id=batch, dataset="stock", panel=panel, batch=index, size=len(records),
                dimensions=len(omega[0]), method=method, r_set=radius, cost_mode=cost_mode,
                threshold_mode=threshold_mode, repeat=repeat,
                r_true=sum(r["truth"] not in r["domain"] for r in records),
                status=None, elapsed_ms=None, first_action_ms=None, expanded_states=None,
                worst_cost=None, ref_cost=None, verified_frac=None, wrong_answer=None,
                peak_rss_mb=None)


def inputs(omega, records, cost_mode, mode):
    domains = [r["domain"] for r in records]
    costs = [r["cost_h"] if cost_mode == "cost_h" else 1 for r in records]
    truth = [r["truth"] for r in records]
    thresholds = ((2, 3, 5, 6) if mode == "biased" else
                  ((len(records) + 1) // 2,) * len(omega[0]))
    return domains, costs, truth, thresholds


def answer(omega, truth, thresholds):
    return tuple(int(sum(omega[v][j] for v in truth) >= k) for j, k in enumerate(thresholds))


def metadata(out, name, workers, panel, script, job_count, dry_run, **extra):
    sources = (Path(script), HERE / "stock_common.py")
    info = run_meta(name, workers, TIME, STATES, dict(
        jobs=job_count, dry_run=dry_run, panel=panel,
        memory_limit_gib=MEM_GIB, finite_state_cap=FINITE_CAP,
        panel_sha256=hashlib.sha256(panel_file(panel).read_bytes()).hexdigest(),
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        **extra))
    write_meta(out / "run_meta.json", info)


def log_row(log, row):
    log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
