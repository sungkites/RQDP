"""Build predicate panels from the authors' Stock and NASDAQ ZIP releases."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal
from functools import lru_cache
import hashlib
from itertools import product
import json
from pathlib import Path
import re
from statistics import median
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "stock"
SIZES = (8, 16, 24, 32)
OMEGA = tuple(product((0, 1), repeat=4))
FEATURES = ("last", "volume", "intraday_return_pct", "session_range_pct")
GOLD_SOURCE = "nasdaq-com"
ARCHIVES = {
    "clean_stock.zip": "e10d2286cab5206dc845676f44188e8c7b8ba461e8bc125b827b48f28bfea257",
    "nasdaq_truth.zip": "69b3b7d3142387bf6292898421f2387e3949432cc39b064760639474c910cebd",
}
T0 = date(2011, 7, 1)
DAYS = tuple(d.isoformat() for i in range(18) if
             (d := T0 + timedelta(days=i)).weekday() < 5 and d != date(2011, 7, 4))
NUMBER = re.compile(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\s*([a-z%]*)")
SUFFIX = {"": 1, "k": 10**3, "thousand": 10**3, "m": 10**6, "mil": 10**6,
          "million": 10**6, "b": 10**9, "bil": 10**9, "billion": 10**9}


def stable_int(value):
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:12], 16)


@lru_cache(maxsize=65_536)
def number(raw, unit):
    cleaned = raw.strip().lower().replace(",", "").replace("$", "").replace("\u2212", "-")
    match = NUMBER.fullmatch(cleaned.strip())
    if not match:
        return None
    value, suffix = match.groups()
    if unit == "volume":
        multiplier = SUFFIX.get(suffix)
    elif unit == "pct":
        multiplier = 1 if suffix in {"", "%"} else None
    else:
        multiplier = 1 if suffix in {"", "usd"} else None
    return Decimal(value) * multiplier if multiplier is not None else None


def features(fields):
    fields = fields + [""] * max(0, 7 - len(fields))
    last, opened = number(fields[1], "price"), number(fields[2], "price")
    volume = number(fields[4], "volume")
    high, low = number(fields[5], "price"), number(fields[6], "price")
    intraday = (100 * (last - opened) / opened
                if last is not None and opened is not None and min(last, opened) > 0 else None)
    daily_range = (100 * (high - low) / low
                   if low is not None and high is not None and 0 < low <= high else None)
    return (last if last is not None and last > 0 else None,
            volume if volume is not None and volume >= 0 else None, intraday, daily_range)


def read_inputs(claims_path, gold_path):
    claims = defaultdict(list)
    gold = {}
    raw_symbols = set()
    raw_sources = set()
    raw_rows = 0
    with ZipFile(claims_path) as claims_zip, ZipFile(gold_path) as gold_zip:
        for day in DAYS:
            with claims_zip.open(f"clean_stock/stock-{day}.txt") as stream:
                for line in stream:
                    raw = line.decode("latin-1").rstrip("\r\n").split("\t")
                    source, symbol = (item.strip().lower() for item in raw[:2])
                    raw_rows += 1
                    raw_sources.add(source)
                    raw_symbols.add(symbol)
                    claims[(day, symbol)].append((source, features(raw[2:])))
            with gold_zip.open(f"nasdaq_truth/stock-{day}-nasdaq-com.txt") as stream:
                for line in stream:
                    raw = line.decode("latin-1").rstrip("\r\n").split("\t")
                    key = (day, raw[0].strip().lower())
                    assert key not in gold
                    gold[key] = features(raw[1:])
    return claims, gold, raw_symbols, raw_sources, raw_rows


def source_medians(claims, cohort):
    """Equal weight for each stock-day in the released NASDAQ reference cohort."""
    columns = [[] for _ in FEATURES]
    for key in cohort:
        source_rows = claims[key]
        for j, col in enumerate(columns):
            entries = [values[j] for source, values in source_rows
                       if source != GOLD_SOURCE and values[j] is not None]
            if entries:
                col.append(median(entries))
    return tuple(Decimal(0) if name == "intraday_return_pct" else median(col)
                 for name, col in zip(FEATURES, columns))


def vector(values, thresholds):
    assert None not in values
    return tuple(int(value > threshold if name == "intraday_return_pct" else value >= threshold)
                 for name, value, threshold in zip(FEATURES, values, thresholds))


def ordered_gold(claims, gold):
    return sorted((key for key, value in gold.items() if key in claims and None not in value),
                  key=lambda key: (stable_int("|".join(key)), key))


def make_panel(claims, gold, ids, thresholds, holdout):
    rows, eligible, sources = [], [], set()
    by_day = Counter()
    conflict = [0] * 4
    numeric_conflict = [0] * 4
    complete_claims = 0
    for key in ids:
        complete = [(source, value) for source, value in claims[key]
                    if None not in value and (not holdout or source != GOLD_SOURCE)]
        if not complete:
            continue
        domain = sorted({OMEGA.index(vector(value, thresholds)) for _, value in complete})
        for j in range(4):
            conflict[j] += len({OMEGA[o][j] for o in domain}) > 1
            numeric_conflict[j] += len({value[j] for _, value in complete}) > 1
        truth = OMEGA.index(vector(gold[key], thresholds))
        rows.append(dict(domain=domain, truth=truth, cost_h=1 + stable_int(f"cost:{'|'.join(key)}") % 4))
        eligible.append(key)
        by_day[key[0]] += 1
        sources.update(source for source, _ in complete)
        complete_claims += len(complete)
    return rows, eligible, dict(evaluation_records=len(rows), unique_symbols=len({k[1] for k in eligible}),
                               effective_sources=len(sources), gold_source_effective=GOLD_SOURCE in sources,
                               complete_claim_rows=complete_claims, records_by_day=dict(sorted(by_day.items())),
                               predicate_conflict_counts=dict(zip(FEATURES, conflict)),
                               numeric_disagreement_counts=dict(zip(FEATURES, numeric_conflict)))


def batch_stats(rows, size):
    n = len(rows) // size
    counts = [sum(r["truth"] not in r["domain"] for r in rows[i * size:(i + 1) * size])
              for i in range(n)]
    return dict(complete_batches=n, tail=len(rows) % size, batches_with_omission=sum(x > 0 for x in counts),
                maximum_batch_omissions=max(counts, default=0),
                omissions_per_batch_histogram=dict(sorted(Counter(counts).items())),
                first_50_batches_with_omission=sum(x > 0 for x in counts[:50]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=DATA / "_upstream")
    args = parser.parse_args()
    paths = [args.source_dir / name for name in ARCHIVES]
    for p in paths:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == ARCHIVES[p.name]
    claims, gold, raw_symbols, raw_sources, raw_rows = read_inputs(*paths)
    ids = ordered_gold(claims, gold)
    cohort = sorted(key for key in gold if key in claims)
    thresholds = source_medians(claims, cohort)
    audit = dict(
        reference="author-distributed nasdaq_truth.zip; one NASDAQ quote reference per stock and date",
        archive_hashes=ARCHIVES, days=DAYS,
        thresholds={name: str(value) for name, value in zip(FEATURES, thresholds)},
        predicate_rules=["last >= median", "volume >= median", "last > open",
                         "100 * (high - low) / low >= median"],
        threshold_scope="pooled median of per-stock-date source medians in the NASDAQ-reference identity cohort, excluding nasdaq-com; no reference values used",
        omega_size=len(OMEGA), raw_source_count=len(raw_sources), raw_symbol_count=len(raw_symbols),
        raw_stock_dates=len(claims), raw_claim_rows=raw_rows, gold_stock_dates=len(gold),
        gold_complete_stock_dates_matched_to_claims=len(ids),
        split="ascending stable_int(date|symbol) then key; partition separately by n; retain complete batches",
        panels={},
    )
    panels = {}
    for name, holdout in (("all_sources", False), ("nasdaq_held_out", True)):
        rows, eligible, details = make_panel(claims, gold, ids, thresholds, holdout)
        details.update(average_candidate_count=sum(len(r["domain"]) for r in rows) / len(rows),
                       candidate_patterns=len({tuple(r["domain"]) for r in rows}),
                       candidate_count_histogram=dict(sorted(Counter(len(r["domain"]) for r in rows).items())),
                       reference_predicate_positive_counts=[sum(OMEGA[r["truth"]][j] for r in rows)
                                                            for j in range(4)],
                       natural_omissions=sum(r["truth"] not in r["domain"] for r in rows),
                       batches={n: batch_stats(rows, n) for n in SIZES})
        panels[name] = (rows, eligible)
        audit["panels"][name] = details
    assert panels["all_sources"][1] == panels["nasdaq_held_out"][1], "reference panels differ in eligibility"
    for name, (rows, _) in panels.items():
        with (DATA / f"stock_{name}_predicates.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(dataset="stock", panel=name, omega=OMEGA,
                           collections=[dict(kind="evaluation", records=rows)]), stream, indent=2)
    with (DATA / "stock_audit.json").open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, indent=2)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
