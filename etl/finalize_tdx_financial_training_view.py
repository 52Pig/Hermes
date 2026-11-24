"""Finalize the strict TDX financial training view.

Reads the already deduplicated PIT view, excludes rows without a verified
availability date, and writes one canonical training table plus field-level
missingness statistics. Source files and the PIT audit view are unchanged.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

CHINA = timezone(timedelta(hours=8))


def atomic_write(path: Path, fieldnames, rows) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".financial-training-", suffix=".tmp.gz", dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        with gzip.open(temp, "wt", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=fieldnames, extrasaction="raise")
            writer.writeheader()
            count = 0
            for row in rows:
                writer.writerow(row)
                count += 1
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return {"file": path.name, "rows": count, "bytes": path.stat().st_size}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(r"D:\tool\dataset"))
    args = parser.parse_args()
    return build(args.root.resolve())


def build(root: Path) -> int:
    pit = root / "source_data" / "tdx" / "financial_facts_pit"
    output = root / "source_data" / "tdx" / "financial_facts_training"
    stats: Counter[str] = Counter()
    total = eligible = 0
    periods = json.loads((pit / "manifest.json").read_text(encoding="utf-8"))["periods"]
    paths = [root / item["file"] for _, item in sorted(periods.items())]
    with gzip.open(paths[0], "rt", encoding="utf-8", newline="") as source:
        fields = list(csv.DictReader(source).fieldnames or [])
    def eligible_rows():
        nonlocal total, eligible
        for path in paths:
            with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                if reader.fieldnames != fields:
                    raise ValueError(f"unexpected training schema in {path}")
                for row in reader:
                    total += 1
                    if row["point_in_time_eligible"] == "true":
                        eligible += 1
                        stats.update(field for field, value in row.items() if not value)
                        yield row
    if not fields:
        raise RuntimeError(f"no PIT partitions under {pit}")
    result = atomic_write(output / "records.csv.gz", fields, eligible_rows())
    field_stats = []
    for field in fields:
        missing = stats[field]
        field_stats.append({"field": field, "missing_rows": missing,
                            "eligible_rows": eligible,
                            "missing_rate": missing / eligible if eligible else 1.0})
    field_stats.sort(key=lambda item: (-item["missing_rate"], item["field"]))
    manifest = {
        "schema_version": 1,
        "dataset": "TDX strict financial training view",
        "generated_at": datetime.now(CHINA).isoformat(),
        "source": str(pit),
        "source_tables": {date: item["source_sha256"] for date, item in periods.items()},
        "policy": "only point_in_time_eligible=true rows; conflicts were cleared in PIT view",
        "total_pit_rows": total,
        "eligible_rows": eligible,
        "excluded_rows": total - eligible,
        "excluded_rate": (total - eligible) / total if total else 1.0,
        "output": result,
        "field_missingness": field_stats,
        "residual_risks": [
            "Each period uses the current official TDX archive. Restated values may postdate the original announcement.",
            "Zero values can represent either a real value or a provider/archive empty value; field semantics remain required.",
        ],
        "restatement_catalog": str(root / "source_data" / "tdx" / "financial_restatements" / "manifest.json"),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "field_missingness.json").write_text(json.dumps(field_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"total_pit_rows": total, "eligible_rows": eligible,
                      "excluded_rows": total - eligible, "output": str(output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
