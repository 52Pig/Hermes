"""Build a point-in-time-safe, deduplicated training view from TDX financial facts.

Usage:
  $py = 'D:/tool/easy_tdx/.venv/Scripts/python.exe'
  $etl = 'D:/tool/pycharm_workspace/Hermes/etl/build_tdx_financial_pit_view.py'
  & $py $etl --root D:/tool/dataset

The source archive and source facts are never edited. Duplicate securities are
collapsed only when all shared facts agree; conflicting FN fields are blanked
in this training view and reported. Rows without a verified announcement date
are preserved but marked point_in_time_eligible=false.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import logging
import os
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

LOG = logging.getLogger("tdx_financial_pit_view")
CHINA = timezone(timedelta(hours=8))
BASE_RELATIVE = Path("source_data/tdx/financial_facts")
OUTPUT_RELATIVE = Path("source_data/tdx/financial_facts_pit")
SUPPLEMENT_RELATIVE = Path("source_data/baostock/financial_announce_dates/announce_dates.jsonl.gz")
EXTRA_COLUMNS = [
    "duplicate_occurrences", "source_record_numbers", "conflicting_fields",
    "availability_date", "availability_source", "point_in_time_eligible",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_announcement_supplement(path: Path) -> dict[tuple[str, str], tuple[str, str]]:
    result: dict[tuple[str, str], tuple[str, str]] = {}
    if not path.is_file():
        return result
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            item = json.loads(line)
            if item.get("status") != "matched":
                continue
            data = item.get("data", {})
            report_date = str(data.get("report_date", ""))
            code = str(data.get("code", ""))
            available = str(data.get("availability_date", ""))
            if len(report_date) == 8 and len(code) == 6 and len(available) == 10:
                result[(report_date, code)] = (available, str(item.get("source", "baostock")))
    return result


def source_file_for(manifest: dict[str, Any], date: str, base: Path) -> Path:
    entry = manifest["reports"][date]
    rel = Path(entry["table_path"])
    parts = rel.parts
    try:
        index = parts.index("financial_facts")
    except ValueError as exc:
        raise ValueError(f"unexpected financial fact path for {date}: {rel}") from exc
    path = base.joinpath(*parts[index + 1:])
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha256_file(path) != entry["table_sha256"]:
        raise ValueError(f"source checksum mismatch: {path}")
    return path


def publish_partition(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".pit-facts-", suffix=".tmp.gz", dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        with gzip.open(temp, "wt", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fieldnames, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
        with gzip.open(temp, "rt", encoding="utf-8", newline="") as source:
            count = sum(1 for _ in csv.DictReader(source))
        if count != len(rows):
            raise ValueError(f"staged row count mismatch: {path}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def build(root: Path) -> dict[str, Any]:
    base = root / BASE_RELATIVE
    source_manifest_path = base / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    supplement = load_announcement_supplement(root / SUPPLEMENT_RELATIVE)
    output = root / OUTPUT_RELATIVE
    dates = sorted(source_manifest.get("reports", {}))
    report = {
        "schema_version": 1,
        "dataset": "TDX point-in-time financial training view",
        "generated_at": datetime.now(CHINA).isoformat(),
        "source_manifest": str(source_manifest_path),
        "source_manifest_sha256": sha256_file(source_manifest_path),
        "announcement_supplement": str(root / SUPPLEMENT_RELATIVE),
        "announcement_supplement_rows": len(supplement),
        "periods": {},
    }
    for date in dates:
        source_path = source_file_for(source_manifest, date, base)
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        with gzip.open(source_path, "rt", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            base_columns = list(reader.fieldnames or [])
            for row in reader:
                grouped[row["code"]].append(row)
        if not grouped:
            raise ValueError(f"empty source period: {date}")

        canonical: list[dict[str, str]] = []
        duplicate_codes = conflict_codes = conflict_fields_total = missing_dates = supplemented_dates = 0
        for code, rows in sorted(grouped.items()):
            row = dict(rows[0])
            all_fields = [field for field in base_columns if field.startswith("FN")]
            conflicts = [
                field for field in all_fields
                if len({item.get(field, "") for item in rows}) > 1
            ]
            if len(rows) > 1:
                duplicate_codes += 1
                row["duplicate_occurrences"] = str(len(rows))
                row["source_record_numbers"] = ",".join(item.get("source_record_number", "") for item in rows)
                row["conflicting_fields"] = ",".join(conflicts)
            else:
                row["duplicate_occurrences"] = "1"
                row["source_record_numbers"] = row.get("source_record_number", "")
                row["conflicting_fields"] = ""
            if conflicts:
                conflict_codes += 1
                conflict_fields_total += len(conflicts)
                # Preserve all unambiguous financial facts while removing ambiguous values.
                for field in conflicts:
                    row[field] = ""

            availability = row.get("announce_date", "")
            availability_source = "tdx_archive" if availability else ""
            if not availability:
                supplemented = supplement.get((date, code))
                if supplemented:
                    availability, availability_source = supplemented
                    supplemented_dates += 1
            if not availability:
                missing_dates += 1
            row["availability_date"] = availability
            row["availability_source"] = availability_source
            row["point_in_time_eligible"] = "true" if availability else "false"
            canonical.append(row)

        fieldnames = base_columns + EXTRA_COLUMNS
        target = output / date / "records.csv.gz"
        publish_partition(target, fieldnames, canonical)
        report["periods"][date] = {
            "file": target.relative_to(root).as_posix(),
            "source_file": source_path.relative_to(root).as_posix(),
            "source_sha256": source_manifest["reports"][date]["table_sha256"],
            "records": len(canonical),
            "duplicate_codes_collapsed": duplicate_codes,
            "conflicting_codes": conflict_codes,
            "conflicting_fields_total": conflict_fields_total,
            "announcement_dates_supplemented": supplemented_dates,
            "announcement_dates_unavailable": missing_dates,
            "output_sha256": sha256_file(target),
            "output_bytes": target.stat().st_size,
        }
        LOG.info("%s rows=%s duplicate_codes=%s conflicts=%s missing_dates=%s",
                 date, len(canonical), duplicate_codes, conflict_codes, missing_dates)

    report["summary"] = {
        "periods": len(dates),
        "records": sum(item["records"] for item in report["periods"].values()),
        "duplicate_codes_collapsed": sum(item["duplicate_codes_collapsed"] for item in report["periods"].values()),
        "conflicting_codes": sum(item["conflicting_codes"] for item in report["periods"].values()),
        "announcement_dates_supplemented": sum(item["announcement_dates_supplemented"] for item in report["periods"].values()),
        "announcement_dates_unavailable": sum(item["announcement_dates_unavailable"] for item in report["periods"].values()),
    }
    temp_manifest = output / f".manifest.{os.getpid()}.tmp"
    temp_manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp_manifest, output / "manifest.json")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(r"D:\tool\dataset"))
    parser.add_argument("--log-file", type=Path)
    args = parser.parse_args()
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers, force=True)
    try:
        report = build(args.root.resolve())
    except Exception:
        LOG.exception("point-in-time financial view build failed")
        return 1
    LOG.info("complete: %s", json.dumps(report["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
