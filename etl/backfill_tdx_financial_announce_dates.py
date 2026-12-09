"""Try to resolve missing TDX financial announcement dates through BaoStock.

Each result is written as a separate, provenance-tagged supplement. The raw
TDX financial facts and quality report are never modified. Codes or periods the
provider cannot match remain explicitly unresolved.

Usage:
  D:/tool/pyclient/python396/python.exe etl/backfill_tdx_financial_announce_dates.py --root D:/tool/dataset
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import re
import socket
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

LOG = logging.getLogger("financial_announce_date_supplement")
CHINA = timezone(timedelta(hours=8))
MAX_RUNTIME_SECONDS = 60 * 60
RETRIES = 3


def bs_code(code: str, market: str) -> str:
    prefix = {"SH": "sh", "SZ": "sz", "BJ": "bj"}.get(str(market).upper())
    if prefix is None:
        prefix = "sh" if code.startswith(("5", "6", "9")) else "bj" if code.startswith(("4", "8")) else "sz"
    return f"{prefix}.{code}"


def quarter_for(report_date: str) -> tuple[int, int]:
    dt = datetime.strptime(report_date, "%Y%m%d")
    return dt.year, (dt.month - 1) // 3 + 1


def query_one(bs: Any, item: dict[str, Any]) -> dict[str, Any]:
    report_date = str(item["report_date"])
    code = str(item["code"])
    market = str(item.get("market") or "")
    year, quarter = quarter_for(report_date)
    provider_code = bs_code(code, market)
    last_error: Exception | None = None
    for attempt in range(RETRIES):
        try:
            result = bs.query_profit_data(code=provider_code, year=year, quarter=quarter)
            if str(result.error_code) != "0":
                raise RuntimeError(f"{result.error_code}: {result.error_msg}")
            candidates = []
            while True:
                if str(result.error_code) != "0":
                    raise RuntimeError(f"{result.error_code}: {result.error_msg}")
                if not result.next():
                    break
                row = dict(zip(result.fields, result.get_row_data()))
                if str(row.get("statDate", "")).replace("-", "") == report_date:
                    candidates.append(row)
            valid = [row for row in candidates if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(row.get("pubDate", "")))]
            if len(valid) == 1:
                return {
                    "schema_version": 1, "source": "baostock", "status": "matched",
                    "data": {"report_date": report_date, "code": code,
                             "provider_code": provider_code,
                             "availability_date": valid[0]["pubDate"],
                             "provider_stat_date": valid[0]["statDate"]},
                }
            status = "no_matching_report" if not candidates else "announcement_date_unavailable"
            return {
                "schema_version": 1, "source": "baostock", "status": status,
                "data": {"report_date": report_date, "code": code, "provider_code": provider_code,
                         "matched_rows": len(candidates)},
            }
        except Exception as exc:
            last_error = exc
            if "not logged" in str(exc).lower() or "10001001" in str(exc):
                login = bs.login()
                if str(login.error_code) != "0":
                    last_error = RuntimeError(f"re-login failed: {login.error_code} {login.error_msg}")
            if attempt + 1 < RETRIES:
                time.sleep(attempt + 1)
    return {
        "schema_version": 1, "source": "baostock", "status": "provider_error",
        "data": {"report_date": report_date, "code": code, "provider_code": provider_code,
                 "error": f"{type(last_error).__name__}: {last_error}"},
    }


def atomic_gzip_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".announce-date-", suffix=".tmp.gz", dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        with gzip.open(temp, "wt", encoding="utf-8", newline="\n") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        with gzip.open(temp, "rt", encoding="utf-8") as source:
            checked = sum(1 for line in source if line.strip())
        if checked != len(rows):
            raise ValueError("staged supplement row count mismatch")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(r"D:\tool\dataset"))
    parser.add_argument("--max-runtime-seconds", type=int, default=MAX_RUNTIME_SECONDS)
    parser.add_argument("--delay-seconds", type=float, default=0.1)
    parser.add_argument("--log-file", type=Path)
    args = parser.parse_args()
    if not 1 <= args.max_runtime_seconds <= MAX_RUNTIME_SECONDS:
        parser.error(f"max-runtime-seconds must be 1..{MAX_RUNTIME_SECONDS}")
    if not 0 <= args.delay_seconds <= 5:
        parser.error("delay-seconds must be 0..5")
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler()] + ([logging.FileHandler(args.log_file, encoding="utf-8")] if args.log_file else []),
                        force=True)
    quality = args.root / "source_data" / "tdx" / "financial_facts" / "quality_report.json"
    report = json.loads(quality.read_text(encoding="utf-8"))
    targets = []
    for date, period in sorted(report.get("reports", {}).items()):
        for row in period.get("announce_date_unavailable", []):
            targets.append({"report_date": date, "code": str(row["code"]),
                            "market": row.get("market_from_code", "")})
    if not targets:
        LOG.info("no announcement dates are missing")
        return 0

    import baostock as bs
    socket.setdefaulttimeout(15)
    login = bs.login()
    if str(login.error_code) != "0":
        LOG.error("BaoStock login failed: %s %s", login.error_code, login.error_msg)
        return 1
    results: list[dict[str, Any]] = []
    started = time.monotonic()
    try:
        for index, item in enumerate(targets, 1):
            result = query_one(bs, item)
            results.append(result)
            if index % 10 == 0 or index == len(targets):
                counts: dict[str, int] = {}
                for entry in results:
                    counts[entry["status"]] = counts.get(entry["status"], 0) + 1
                LOG.info("progress %s/%s status=%s elapsed=%.1fs", index, len(targets), counts, time.monotonic()-started)
            if time.monotonic() - started > args.max_runtime_seconds:
                raise TimeoutError(f"runtime cap after {index}/{len(targets)} records")
            if args.delay_seconds:
                time.sleep(args.delay_seconds)
    finally:
        bs.logout()

    output = args.root / "source_data" / "baostock" / "financial_announce_dates"
    atomic_gzip_jsonl(output / "announce_dates.jsonl.gz", results)
    counts: dict[str, int] = {}
    for row in results:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    metadata = {
        "schema_version": 1, "source": "baostock.query_profit_data",
        "generated_at": datetime.now(CHINA).isoformat(),
        "tdx_quality_report": str(quality), "records": len(results), "status_counts": counts,
        "notes": "Supplement only; unmatched or unavailable dates remain null in the TDX raw archive.",
    }
    (output / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LOG.info("published %s records: %s", len(results), counts)
    return 1 if counts.get("provider_error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
