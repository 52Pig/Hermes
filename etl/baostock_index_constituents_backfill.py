"""Archive historical membership snapshots for CSI 300, SSE 50 and CSI 500.

BaoStock exposes historical snapshots for these three broad indexes. Querying
month-end trading dates captures each provider-reported effective update date;
the archive stores that effective date and the query date separately.

Usage (PowerShell):
  $py = 'D:/tool/pyclient/python396/python.exe'
  $etl = 'D:/tool/pycharm_workspace/Hermes/etl/baostock_index_constituents_backfill.py'
  & $py $etl --backfill --root D:/tool/dataset
  & $py $etl --latest --root D:/tool/dataset
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import re
import socket
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

LOG = logging.getLogger("baostock_index_constituents")
CHINA = timezone(timedelta(hours=8))
DEFAULT_ROOT = Path(r"D:\tool\dataset")
INDEXES = {
    "CSI300": ("000300.SH", "query_hs300_stocks"),
    "SSE50": ("000016.SH", "query_sz50_stocks"),
    "CSI500": ("000905.SH", "query_zz500_stocks"),
}
MAX_RUNTIME_SECONDS = 4 * 60 * 60


def trading_dates(root: Path) -> list[str]:
    dates: set[str] = set()
    for base, pattern in [
        (root / "source_data" / "quant_data", "hs_quant_base_*.json"),
        (root / "quant_data", "hs_quant_base_*.json"),
    ]:
        if base.is_dir():
            for path in base.rglob(pattern):
                match = re.search(r"20\d{6}", path.name)
                if match and path.stat().st_size > 0:
                    dates.add(match.group())
    if not dates:
        raise FileNotFoundError(f"no dated A-share files under {root}/quant_data")
    return sorted(dates)


def month_ends(dates: list[str], start: str, end: str) -> list[str]:
    months: dict[str, str] = {}
    for day in dates:
        if start <= day <= end:
            months[day[:6]] = day
    return [months[key] for key in sorted(months)]


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with temp.open("rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_archive(path: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".baostock-index-", suffix=".tmp.gz", dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        with gzip.open(temp, "wt", encoding="utf-8", newline="\n", compresslevel=6) as out:
            for row in records:
                out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        with temp.open("rb+") as stream:
            os.fsync(stream.fileno())
        with gzip.open(temp, "rt", encoding="utf-8") as source:
            count = sum(1 for line in source if line.strip())
        if count != len(records):
            raise ValueError(f"snapshot validation failed: {path}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return {"file": path.name, "snapshot_count": count, "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "first_effective_date": min(x["effective_date"] for x in records) if records else None,
            "last_effective_date": max(x["effective_date"] for x in records) if records else None}


def read_result(result: Any, queried_as_of: str, index_code: str) -> tuple[str, list[dict[str, str]]]:
    if str(result.error_code) != "0":
        raise RuntimeError(f"BaoStock {result.error_code}: {result.error_msg}")
    if not result.fields or not {"updateDate", "code", "code_name"}.issubset(result.fields):
        raise ValueError(f"unexpected BaoStock fields for {index_code}: {result.fields}")
    members: list[dict[str, str]] = []
    effective_dates: set[str] = set()
    while True:
        if str(result.error_code) != "0":
            raise RuntimeError(f"BaoStock iteration {result.error_code}: {result.error_msg}")
        if not result.next():
            break
        row = dict(zip(result.fields, result.get_row_data()))
        effective = str(row.get("updateDate") or "").replace("-", "")
        code = str(row.get("code") or "")
        if not re.fullmatch(r"\d{8}", effective) or not re.fullmatch(r"(?:sh|sz|bj)\.\d{6}", code):
            raise ValueError(f"invalid constituent row for {index_code} queried {queried_as_of}: {row}")
        effective_dates.add(effective)
        members.append({"code": code, "name": str(row.get("code_name") or "")})
    if not members:
        raise RuntimeError(f"empty constituent snapshot for {index_code} on {queried_as_of}")
    if len(effective_dates) != 1:
        raise ValueError(f"multiple effective dates for {index_code} queried {queried_as_of}: {effective_dates}")
    members.sort(key=lambda row: row["code"])
    if len({row["code"] for row in members}) != len(members):
        raise ValueError(f"duplicate constituent codes for {index_code} on {queried_as_of}")
    return next(iter(effective_dates)), members


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--backfill", action="store_true", help="sample each month-end since 2017 and retain every effective change")
    mode.add_argument("--latest", action="store_true", help="query the most recent completed local trade date")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--from-date", default="20170101")
    parser.add_argument("--to-date")
    parser.add_argument("--max-runtime-seconds", type=int, default=MAX_RUNTIME_SECONDS)
    parser.add_argument("--delay-seconds", type=float, default=0.1)
    parser.add_argument("--log-file", type=Path)
    args = parser.parse_args()
    if args.max_runtime_seconds < 1 or args.max_runtime_seconds > MAX_RUNTIME_SECONDS:
        parser.error(f"max-runtime-seconds must be 1..{MAX_RUNTIME_SECONDS}")
    if not 0 <= args.delay_seconds <= 5:
        parser.error("delay-seconds must be 0..5")
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler()] + ([logging.FileHandler(args.log_file, encoding="utf-8")] if args.log_file else []),
                        force=True)
    root = args.root.resolve()
    dates = trading_dates(root)
    end = min(args.to_date or dates[-1], dates[-1])
    if args.latest:
        requested_dates = [end]
    else:
        requested_dates = month_ends(dates, args.from_date, end)
    if not requested_dates:
        raise ValueError("no trading dates selected")

    import baostock as bs
    socket.setdefaulttimeout(15)
    login = bs.login()
    if str(login.error_code) != "0":
        LOG.error("BaoStock login failed: %s %s", login.error_code, login.error_msg)
        return 1

    output = root / "source_data" / "baostock" / "index_constituents"
    path_by_index = {name: output / f"{symbol.replace('.', '_')}.jsonl.gz"
                     for name, (symbol, _) in INDEXES.items()}
    existing: dict[str, dict[str, dict[str, Any]]] = {}
    for name, path in path_by_index.items():
        records: dict[str, dict[str, Any]] = {}
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as source:
                for line in source:
                    item = json.loads(line)
                    records[item["effective_date"]] = item
        existing[name] = records

    started = time.monotonic()
    errors: list[str] = []
    completed = 0
    try:
        for queried in requested_dates:
            query_date = datetime.strptime(queried, "%Y%m%d").strftime("%Y-%m-%d")
            for index_name, (symbol, method_name) in INDEXES.items():
                method = getattr(bs, method_name)
                last_error: Exception | None = None
                for attempt in range(3):
                    try:
                        effective, members = read_result(method(date=query_date), query_date, symbol)
                        previous = existing[index_name].get(effective)
                        record = {
                            "schema_version": 1, "source": "baostock",
                            "dataset": "historical_index_constituents", "index_code": symbol,
                            "queried_as_of": queried, "effective_date": effective,
                            "observed_at": datetime.now(CHINA).isoformat(),
                            "member_count": len(members), "has_weights": False, "members": members,
                        }
                        if previous and previous["members"] != members:
                            raise ValueError(f"conflicting membership for existing effective date {effective}")
                        existing[index_name][effective] = record
                        last_error = None
                        break
                    except Exception as exc:
                        last_error = exc
                        if "not logged" in str(exc).lower() or "10001001" in str(exc):
                            relogin = bs.login()
                            if str(relogin.error_code) != "0":
                                last_error = RuntimeError(f"relogin failed: {relogin.error_code} {relogin.error_msg}")
                        if attempt < 2:
                            time.sleep(1.0 * (attempt + 1))
                if last_error:
                    message = f"{symbol} asof={queried}: {type(last_error).__name__}: {last_error}"
                    errors.append(message)
                    LOG.error("%s", message)
                completed += 1
                if completed % 12 == 0 or completed == len(requested_dates) * len(INDEXES):
                    LOG.info("progress %s/%s snapshots; unique effective snapshots=%s",
                             completed, len(requested_dates) * len(INDEXES),
                             sum(len(value) for value in existing.values()))
                if time.monotonic() - started > args.max_runtime_seconds:
                    raise TimeoutError(f"runtime cap after {completed} snapshot queries")
                if args.delay_seconds:
                    time.sleep(args.delay_seconds)
    finally:
        bs.logout()

    manifests = {}
    for name, path in path_by_index.items():
        records = [existing[name][key] for key in sorted(existing[name])]
        if records:
            manifests[name] = write_archive(path, records)
    manifest = {
        "schema_version": 1, "dataset": "BaoStock historical major-index constituents",
        "provider": "BaoStock query_hs300_stocks/query_sz50_stocks/query_zz500_stocks",
        "generated_at": datetime.now(CHINA).isoformat(),
        "coverage_note": "Monthly query dates are sampled; effective_date is the provider-reported constituent update date. Snapshots contain membership only, no weights.",
        "query_dates": requested_dates, "indexes": manifests, "failed_queries": errors,
    }
    atomic_json(output / "manifest.json", manifest)
    LOG.info("finished: snapshots=%s failures=%s output=%s",
             sum(len(existing[name]) for name in existing), len(errors), output)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
