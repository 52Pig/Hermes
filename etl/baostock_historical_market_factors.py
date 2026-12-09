"""Backfill BaoStock daily valuation and trade-status rows for historical A shares.

Usage (PowerShell):
  $py = 'D:/tool/pyclient/python396/python.exe'
  $etl = 'D:/tool/pycharm_workspace/Hermes/etl/baostock_historical_market_factors.py'
  # Backfill 2017-2021 from the existing A-share symbol files.
  & $py $etl --from-date 20170101 --to-date 20211231 --root D:/tool/dataset
  # Resume is automatic; a small bounded smoke run can use --max-codes 3.
  & $py $etl --from-date 20170101 --to-date 20211231 --max-codes 3 --root D:/tool/dataset

Output is one gzip JSONL partition per security. This keeps raw BaoStock fields
separate from TDX/Eastmoney snapshots and records trade status, PE/PB/PS/PCF,
turnover and daily percent change. BaoStock historical rows are vendor history,
not a revision-complete point-in-time financial archive.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import math
import os
import re
import socket
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

LOG = logging.getLogger("baostock_historical_market_factors")
CHINA = timezone(timedelta(hours=8))
DEFAULT_ROOT = Path(r"D:\tool\dataset")
DEFAULT_SOURCE = Path(r"D:\tool\dataset\baostock_qfq_daily_2017_2021")
FIELDS = "date,code,tradestatus,turn,pctChg,peTTM,pbMRQ,psTTM,pcfNcfTTM"
MAX_RUNTIME_SECONDS = 8 * 60 * 60
MAX_CODES = 5_000
RETRIES = 3


def normalize_code(value: str) -> str | None:
    value = str(value).strip().upper()
    suffix_match = re.fullmatch(r"(\d{6})\.(SH|SZ|BJ)", value)
    if suffix_match:
        code, suffix = suffix_match.groups()
        market = {"SH": "sh", "SZ": "sz", "BJ": "bj"}[suffix]
        return f"{market}.{code}"
    if not re.fullmatch(r"\d{6}", value):
        return None
    prefix = value[0]
    market = "sh" if prefix in "569" else "bj" if prefix in "48" else "sz"
    return f"{market}.{value}"


def universe(source_dir: Path) -> list[str]:
    if not source_dir.is_dir():
        raise FileNotFoundError(f"BaoStock symbol history not found: {source_dir}")
    codes = {normalize_code(path.stem) for path in source_dir.glob("*.csv")}
    return sorted(code for code in codes if code)


def optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def read_response(result: Any, code: str) -> list[dict[str, Any]]:
    if str(result.error_code) != "0":
        raise RuntimeError(f"BaoStock {result.error_code}: {result.error_msg}")
    rows: list[dict[str, Any]] = []
    while True:
        if str(result.error_code) != "0":
            raise RuntimeError(f"BaoStock iteration {result.error_code}: {result.error_msg}")
        if not result.next():
            break
        raw = dict(zip(result.fields, result.get_row_data()))
        trade_date = str(raw.get("date") or "")
        datetime.strptime(trade_date, "%Y-%m-%d")
        rows.append({
            "trade_date": trade_date.replace("-", ""),
            "code": str(raw.get("code") or code),
            "tradestatus": int(raw["tradestatus"]) if str(raw.get("tradestatus", "")).isdigit() else None,
            "turn": optional_float(raw.get("turn")),
            "pct_change": optional_float(raw.get("pctChg")),
            "pe_ttm": optional_float(raw.get("peTTM")),
            "pb_mrq": optional_float(raw.get("pbMRQ")),
            "ps_ttm": optional_float(raw.get("psTTM")),
            "pcf_ocf_ttm": optional_float(raw.get("pcfNcfTTM")),
            "adjustment": "none",
        })
    return rows


def output_path(root: Path, code: str) -> Path:
    safe = code.replace(".", "_")
    return root / "source_data" / "baostock" / "historical_market_factors" / "by_symbol" / f"{safe}.jsonl.gz"


def validate_existing(path: Path, code: str) -> dict[str, Any] | None:
    count = 0
    dates: list[str] = []
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                data = item.get("data", {})
                if item.get("dataset") != "historical_market_factors" or data.get("code") != code:
                    return None
                dates.append(data["trade_date"])
                count += 1
    except (OSError, EOFError, json.JSONDecodeError, KeyError):
        return None
    if count == 0:
        return None
    return {"file": path.name, "status": "complete", "records": count,
            "first_date": min(dates), "last_date": max(dates),
            "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write_symbol(path: Path, code: str, rows: list[dict[str, Any]], observed_at: str) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".baostock-history-", suffix=".tmp.gz", dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        with gzip.open(temp, "wt", encoding="utf-8", newline="\n", compresslevel=6) as out:
            for row in rows:
                record = {"schema_version": 1, "source": "baostock",
                          "dataset": "historical_market_factors",
                          "partition": row["trade_date"], "observed_at": observed_at,
                          "data": row}
                out.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        with temp.open("rb+") as stream:
            os.fsync(stream.fileno())
        with gzip.open(temp, "rt", encoding="utf-8") as stream:
            check = sum(1 for _ in stream)
        if check != len(rows):
            raise ValueError(f"staged row count mismatch for {code}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return {"file": path.name, "status": "complete", "records": len(rows),
            "first_date": min(row["trade_date"] for row in rows),
            "last_date": max(row["trade_date"] for row in rows),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-date", default="20170101")
    parser.add_argument("--to-date", default="20211231")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--max-codes", type=int, help="bounded smoke run; normal runs use the whole universe")
    parser.add_argument("--delay-seconds", type=float, default=0.03)
    parser.add_argument("--max-runtime-seconds", type=int, default=MAX_RUNTIME_SECONDS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--log-file", type=Path)
    args = parser.parse_args()
    start = datetime.strptime(args.from_date, "%Y%m%d")
    end = datetime.strptime(args.to_date, "%Y%m%d")
    if start > end or start.year < 1990 or end > datetime.now(CHINA).replace(tzinfo=None):
        parser.error("invalid requested date range")
    if args.max_codes is not None and not 1 <= args.max_codes <= MAX_CODES:
        parser.error(f"--max-codes must be 1..{MAX_CODES}")
    if args.max_runtime_seconds < 1 or args.max_runtime_seconds > MAX_RUNTIME_SECONDS:
        parser.error(f"--max-runtime-seconds must be 1..{MAX_RUNTIME_SECONDS}")
    if not 0 <= args.delay_seconds <= 5:
        parser.error("--delay-seconds must be 0..5")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers, force=True)

    import baostock as bs
    # BaoStock's client uses sockets without setting a timeout itself.
    socket.setdefaulttimeout(20)
    codes = universe(args.source_dir)
    if args.max_codes:
        codes = codes[:args.max_codes]
    target = args.root / "source_data" / "baostock" / "historical_market_factors"
    manifest_path = target / "manifest.json"
    old_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    symbols = dict(old_manifest.get("symbols", {}))
    LOG.info("BaoStock symbols=%s range=%s..%s", len(codes), args.from_date, args.to_date)

    login = bs.login()
    if str(login.error_code) != "0":
        LOG.error("BaoStock login failed: %s %s", login.error_code, login.error_msg)
        return 1
    started = time.monotonic()
    errors: list[str] = []
    completed = 0
    observed_at = datetime.now(CHINA).isoformat()
    try:
        for code in codes:
            path = output_path(args.root, code)
            if path.exists() and not args.force:
                existing = validate_existing(path, code)
                if existing and existing["first_date"] <= args.from_date and existing["last_date"] >= args.to_date:
                    symbols[code] = existing
                    completed += 1
                    continue
            error: Exception | None = None
            rows: list[dict[str, Any]] = []
            for attempt in range(RETRIES):
                try:
                    result = bs.query_history_k_data_plus(
                        code, FIELDS, start_date=start.strftime("%Y-%m-%d"),
                        end_date=end.strftime("%Y-%m-%d"), frequency="d", adjustflag="3",
                    )
                    rows = read_response(result, code)
                    error = None
                    break
                except Exception as exc:
                    error = exc
                    if "not logged" in str(exc).lower() or "10001001" in str(exc):
                        login = bs.login()
                        if str(login.error_code) != "0":
                            error = RuntimeError(f"re-login failed: {login.error_code} {login.error_msg}")
                    if attempt + 1 < RETRIES:
                        time.sleep(1.0 * (attempt + 1))
            if error:
                errors.append(f"{code}: {type(error).__name__}: {error}")
                symbols[code] = {"status": "failed", "error": str(error)}
            elif rows:
                meta = write_symbol(path, code, rows, observed_at)
                symbols[code] = meta
            else:
                symbols[code] = {"status": "no_history", "records": 0}
            completed += 1
            if completed % 25 == 0 or completed == len(codes):
                atomic_json(manifest_path, {
                    "schema_version": 1, "dataset": "BaoStock historical market factors",
                    "source": "BaoStock query_history_k_data_plus",
                    "requested_date_range": [args.from_date, args.to_date],
                    "field_contract": {
                        "tradestatus": "BaoStock daily trade-status field; 1 traded, 0 suspended when supplied.",
                        "pe_ttm": "PE_TTM, vendor historical daily valuation.",
                        "pb_mrq": "PB_MRQ, vendor historical daily valuation.",
                        "ps_ttm": "PS_TTM, vendor historical daily valuation.",
                        "pcf_ocf_ttm": "PCF_NCF_TTM, vendor historical daily valuation.",
                        "turn": "Turnover rate, vendor unit preserved.",
                        "pct_change": "Daily percentage change, vendor unit preserved.",
                    },
                    "generated_at": datetime.now(CHINA).isoformat(),
                    "symbol_count": len(symbols), "symbols": symbols,
                })
                LOG.info("progress %s/%s; files=%s errors=%s elapsed=%.1fs",
                         completed, len(codes), sum(v.get("status") == "complete" for v in symbols.values()),
                         len(errors), time.monotonic() - started)
            if time.monotonic() - started > args.max_runtime_seconds:
                raise TimeoutError(f"runtime cap after {completed}/{len(codes)} symbols")
            if args.delay_seconds:
                time.sleep(args.delay_seconds)
    finally:
        bs.logout()
    states: dict[str, int] = {}
    for item in symbols.values():
        states[item.get("status", "unknown")] = states.get(item.get("status", "unknown"), 0) + 1
    LOG.info("finished symbols=%s states=%s", len(symbols), states)
    if errors:
        LOG.error("first failures: %s", "; ".join(errors[:10]))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
