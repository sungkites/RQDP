"""Add reference omission counts and precise hardware provenance to exp2 logs.

The initial streamed file is moved to an immutable backup, not overwritten.
Only deterministic metadata fields are added; statuses, times, and costs remain
byte-for-byte equivalent after JSON decoding.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from common import OUT, cpu_model, selected_batches


def main():
    source = OUT / "exp2_relaxed_budget_raw.jsonl"
    backup = OUT / "exp2_relaxed_budget_raw_before_metadata.jsonl"
    if backup.exists():
        raise FileExistsError(backup)
    mapping = {}
    for meta, _, records in selected_batches((16, 24, 32)):
        key = f'{meta["dataset"]}:{meta["kind"]}:n{meta["size"]}:g{meta["group"]}'
        mapping[key] = sum(row["truth"] not in row["domain"] for row in records)
    rows = [json.loads(line) for line in source.open(encoding="utf-8") if line.strip()]
    if len(rows) != 4950:
        raise ValueError(f"Expected 4950 completed rows, observed {len(rows)}")
    for row in rows:
        key = row["task_id"].split(":r", 1)[0]
        actual = mapping[key]
        if row["r_true"] not in (None, actual):
            raise ValueError((key, row["r_true"], actual))
        row["r_true"] = actual
        if row["reference_valid"] != (actual <= row["r_set"]):
            raise ValueError("Reference-valid flag changed")
    # Validate all rows before moving the original.
    source.rename(backup)
    with source.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta_path = OUT / "run_meta.json"
    original_meta = OUT / "run_meta_before_hardware_detail.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_path.rename(original_meta)
        meta["cpu_model"] = cpu_model()
        meta["source_script_sha256_at_run"] = "759970c495618598d4cd7537b138a3ba08252416ff78f8a105a4c62d4a7a71e1"
        meta["metadata_enrichment"] = "r_true and CPU model only; original raw and meta retained as backups"
        with meta_path.open("x", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    print(json.dumps({"rows": len(rows), "raw_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "backup_sha256": hashlib.sha256(backup.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
