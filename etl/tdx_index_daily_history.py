"""Backfill and refresh unadjusted daily OHLCV for indexes in index_pools.json.

  $py = 'D:/tool/easy_tdx/.venv/Scripts/python.exe'
  $etl = 'D:/tool/pycharm_workspace/Hermes/etl/tdx_index_daily_history.py'
  & $py $etl --backfill --root D:/tool/dataset --workers 4
  & $py $etl --latest --root D:/tool/dataset

Output: one gzip JSONL file per index under index_data/tdx/index_daily.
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
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

LOG = logging.getLogger("tdx_index_daily_history")
CHINA = timezone(timedelta(hours=8))
DEFAULT_ROOT = Path(r"D:\tool\dataset")
DEFAULT_TDX_SOURCE = Path(r"D:\tool\easy_tdx\src")
MAX_BARS = 10_000
TDX_PAGE_SIZE = 700
MAX_RUNTIME = 4 * 60 * 60
SYMBOL_RE = re.compile(r"^(\d{6})\.(SH|SZ|BJ)$")
FIELDS = {
    "datetime": "Trading date, YYYY-MM-DD.",
    "open": "Unadjusted index open; source unit preserved.",
    "high": "Unadjusted index high; source unit preserved.",
    "low": "Unadjusted index low; source unit preserved.",
    "close": "Unadjusted index close; source unit preserved.",
    "vol": "Source volume; native index unit preserved.",
    "amount": "Source turnover amount; native unit preserved.",
}
CLIENTS = threading.local()
EASTMONEY_REQUEST_LOCK = threading.Lock()
EASTMONEY_LAST_REQUEST = 0.0


def load_api(source: Path) -> Any:
    if sys.version_info < (3, 10):
        raise RuntimeError("easy_tdx requires Python 3.10 or newer")
    if not source.is_dir():
        raise FileNotFoundError(source)
    sys.path.insert(0, str(source.resolve()))
    import easy_tdx as api
    return api


def completed_cutoff() -> str:
    now = datetime.now(CHINA)
    day = now.date() if now.time() >= dt_time(16, 0) else now.date() - timedelta(days=1)
    return day.strftime("%Y%m%d")


def load_pool(path: Path, api: Any) -> list[tuple[int, str, str]]:
    pool = json.loads(path.read_text(encoding="utf-8-sig"))
    result = set()
    for key, value in pool.items():
        symbol = str(value.get("code", key) if isinstance(value, dict) else key)
        match = SYMBOL_RE.fullmatch(symbol)
        if not match:
            raise ValueError(f"invalid index symbol: {symbol}")
        code, suffix = match.groups()
        market = {"SH": api.Market.SH, "SZ": api.Market.SZ, "BJ": api.Market.BJ}[suffix]
        result.add((int(market), code, symbol))
    if not result:
        raise ValueError("empty index pool")
    return sorted(result, key=lambda item: item[2])


def make_record(symbol: str, observed_at: str, row: Any, source: str) -> dict[str, Any]:
    dt = row.datetime.to_pydatetime() if hasattr(row.datetime, "to_pydatetime") else row.datetime
    values = {k: float(getattr(row, k)) for k in ("open", "high", "low", "close", "vol", "amount")}
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError(f"non-finite daily bar: {symbol} {dt}")
    if values["vol"] < 0 or values["amount"] < 0:
        raise ValueError(f"negative amount/volume: {symbol} {dt}")
    data = {"datetime": dt.strftime("%Y-%m-%d"), **values}
    if not (0 < values["low"] <= min(values["open"], values["close"]) <= max(values["open"], values["close"]) <= values["high"]):
        data["quality_flags"] = ["source_ohlc_inconsistent"]
    return {
        "schema_version": 1, "source": "tdx", "dataset": "index_daily",
        "symbol": symbol, "observed_at": observed_at, "adjustment": "none",
        "source_detail": source,
        "data": data,
    }


def path_for(root: Path, symbol: str) -> Path:
    return root / "index_data" / "tdx" / "index_daily" / f"{symbol.replace('.', '_')}.jsonl.gz"


def read_records(path: Path, symbol: str) -> dict[str, dict[str, Any]]:
    result = {}
    if not path.exists():
        return result
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row.get("dataset") != "index_daily" or row.get("symbol") != symbol:
                raise ValueError(f"invalid record in {path}")
            result[row["data"]["datetime"]] = row
    if not result:
        raise ValueError(f"empty index archive: {path}")
    return result


def write_records(path: Path, records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".index-daily-", suffix=".tmp.gz", dir=path.parent)
    os.close(fd)
    temp = Path(name)
    try:
        with gzip.open(temp, "wt", encoding="utf-8", newline="\n", compresslevel=6) as out:
            for day in sorted(records):
                out.write(json.dumps(records[day], ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        with temp.open("rb+") as out:
            os.fsync(out.fileno())
        with gzip.open(temp, "rt", encoding="utf-8") as source:
            count = sum(1 for line in source if line.strip())
        if count != len(records):
            raise ValueError(f"staged row count mismatch: {path}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    anomaly_rows = sum(bool(row["data"].get("quality_flags")) for row in records.values())
    return {
        "status": "review" if anomaly_rows else "complete", "file": path.name, "records": count,
        "first_date": min(records), "last_date": max(records),
        "bytes": path.stat().st_size, "sha256": digest,
        "quality_anomaly_rows": anomaly_rows,
    }


def write_manifest(root: Path, instruments: dict[str, Any], start: str | None, end: str, mode: str) -> None:
    path = root / "index_data" / "tdx" / "index_daily" / "manifest.json"
    obj = {
        "schema_version": 1, "dataset": "Historical daily index bars",
        "source": "TDX MAC and Eastmoney (per-record source_detail)", "adjustment": "per-record",
        "field_contract": FIELDS, "generated_at": datetime.now(CHINA).isoformat(),
        "requested_start_date": start, "requested_end_date": end, "last_mode": mode,
        "instrument_count": len(instruments),
        "complete_instruments": sum(x.get("status") == "complete" for x in instruments.values()),
        "instruments": instruments,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def fetch_eastmoney_index(market: int, code: str, start: str | None, end: str) -> pd.DataFrame:
    """Fetch raw daily index bars when TDX does not serve an index response."""
    global EASTMONEY_LAST_REQUEST
    secid_prefix = {0: "0", 1: "1"}.get(market)
    if secid_prefix is None:
        return pd.DataFrame()
    page_limit = MAX_BARS
    if start:
        span_days = (datetime.strptime(end, "%Y%m%d").date() - datetime.strptime(start, "%Y%m%d").date()).days
        page_limit = min(MAX_BARS, max(20, span_days + 10))
    params = urllib.parse.urlencode({
        "secid": f"{secid_prefix}.{code}",
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101", "fqt": "0",
        "beg": start or "19900101", "end": end, "lmt": str(page_limit),
    })
    request = urllib.request.Request(
        f"https://push2his.eastmoney.com/api/qt/stock/kline/get?{params}",
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130 Safari/537.36",
            "Referer": "https://quote.eastmoney.com/",
            "Origin": "https://quote.eastmoney.com",
            "Connection": "close",
        },
    )
    last_error: Exception | None = None
    payload = None
    for attempt in range(3):
        with EASTMONEY_REQUEST_LOCK:
            delay = 1.0 - (time.monotonic() - EASTMONEY_LAST_REQUEST)
            if delay > 0:
                time.sleep(delay)
            EASTMONEY_LAST_REQUEST = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=12) as response:
                payload = json.loads(response.read())
            break
        except (OSError, urllib.error.URLError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (2 ** attempt))
    if payload is None:
        raise RuntimeError(f"Eastmoney request failed after 3 attempts: {last_error}")
    data = payload.get("data") or {}
    if payload.get("rc") != 0 or data.get("code") != code:
        raise RuntimeError(f"Eastmoney index request failed: {payload.get('message', payload.get('msg'))}")
    rows = data.get("klines") or []
    parsed = []
    for raw in rows:
        fields = raw.split(",")
        if len(fields) < 7:
            raise ValueError(f"malformed Eastmoney index bar: {raw}")
        parsed.append({
            "datetime": pd.Timestamp(fields[0]),
            "open": float(fields[1]), "close": float(fields[2]),
            "high": float(fields[3]), "low": float(fields[4]),
            "vol": float(fields[5]), "amount": float(fields[6]),
        })
    if len(parsed) > MAX_BARS:
        raise RuntimeError(f"Eastmoney returned more than {MAX_BARS} bars for {code}")
    frame = pd.DataFrame(parsed)
    if not frame.empty and frame["datetime"].duplicated().any():
        raise ValueError(f"duplicate Eastmoney index dates for {code}")
    return frame.sort_values("datetime").reset_index(drop=True) if not frame.empty else frame


def fetch_one(item: tuple[int, str, str], host: str, port: int, api: Any,
              count: int, start: str | None, end: str, observed: str) -> tuple[str, dict[str, dict[str, Any]], str | None]:
    market, code, symbol = item
    frame: pd.DataFrame | None = None
    source = "tdx"
    tdx_error: Exception | None = None
    for attempt in range(3):
        try:
            client = getattr(CLIENTS, "client", None)
            if client is None:
                client = api.MacClient(host, port, timeout=10, auto_reconnect=False, heartbeat_interval=0)
                client.connect()
                CLIENTS.client = client
            pages = []
            fetched = 0
            while fetched < count:
                page_size = min(TDX_PAGE_SIZE, count - fetched)
                page = client.get_stock_kline(
                    api.Market(market),
                    code,
                    api.Period.DAILY,
                    start=fetched,
                    count=page_size,
                    adjust=api.Adjust.NONE,
                )
                if page is None or page.empty:
                    break
                pages.append(page)
                fetched += len(page)
                if len(page) < page_size:
                    break
            if pages:
                frame = pd.concat(pages, ignore_index=True).sort_values("datetime").reset_index(drop=True)
            break
        except Exception as exc:
            tdx_error = exc
            try:
                client = getattr(CLIENTS, "client", None)
                if client is not None:
                    client.close()
            except Exception:
                pass
            CLIENTS.client = None
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))

    if frame is None or frame.empty:
        fallback_start = start
        if not fallback_start and count != MAX_BARS:
            recent_start = datetime.strptime(end, "%Y%m%d").date() - timedelta(days=30)
            fallback_start = recent_start.strftime("%Y%m%d")
        try:
            frame = fetch_eastmoney_index(market, code, fallback_start, end)
            source = "eastmoney"
        except Exception as exc:
            details = f"{type(exc).__name__}: {exc}"
            if tdx_error:
                details = f"TDX {type(tdx_error).__name__}: {tdx_error}; Eastmoney {details}"
            return symbol, {}, details
    if frame.empty:
        return symbol, {}, None
    if frame["datetime"].duplicated().any():
        return symbol, {}, f"ValueError: overlapping daily pages for {symbol}"
    dates = frame["datetime"].dt.strftime("%Y%m%d")
    mask = dates <= end
    if start:
        mask &= dates >= start
    result = {}
    previous = ""
    for row in frame[mask].itertuples(index=False):
        item_record = make_record(symbol, observed, row, source)
        day = item_record["data"]["datetime"]
        if day <= previous:
            return symbol, {}, f"ValueError: duplicate or unsorted daily dates for {symbol}"
        previous = day
        result[day] = item_record
    if count == MAX_BARS and len(frame) >= count:
        return symbol, {}, f"RuntimeError: history may be truncated at {count} bars for {symbol}"
    return symbol, result, None


def run(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    api = load_api(args.tdx_source)
    pool = load_pool(root / "index_pools.json", api)
    if args.symbol:
        requested = set(args.symbol)
        known = {item[2] for item in pool}
        unknown = requested - known
        if unknown:
            raise ValueError(f"symbols are not in index pool: {sorted(unknown)}")
        pool = [item for item in pool if item[2] in requested]
    cutoff = completed_cutoff()
    end = min(args.end_date, cutoff) if args.end_date else cutoff
    start = args.start_date
    for value, label in ((start, "start-date"), (args.end_date, "end-date")):
        if value:
            datetime.strptime(value, "%Y%m%d")
    if start and start > end:
        raise ValueError("start-date is after end-date")
    probe = api.MacClient.from_best_host(timeout=8, auto_reconnect=False, heartbeat_interval=0)
    host, port = probe._host, probe._port
    probe.close()
    manifest = root / "index_data" / "tdx" / "index_daily" / "manifest.json"
    old = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    instruments = dict(old.get("instruments", {}))
    errors = []
    completed = 0
    started = time.monotonic()
    mode = "latest" if args.latest else "backfill"
    count = 10 if args.latest else MAX_BARS
    observed = datetime.now(CHINA).isoformat()
    LOG.info(
        "TDX %s:%s; indexes=%s mode=%s max_bars_per_index=%s page_size=%s",
        host, port, len(pool), mode, count, TDX_PAGE_SIZE,
    )
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(fetch_one, item, host, port, api, count, start, end, observed): item[2]
            for item in pool
        }
        for future in as_completed(futures):
            symbol = futures[future]
            completed += 1
            try:
                symbol, fetched, error = future.result()
                if error:
                    errors.append(f"{symbol}: {error}")
                    target = path_for(root, symbol)
                    if target.exists():
                        previous = dict(instruments.get(symbol, {}))
                        previous["last_refresh_error"] = error
                        previous["last_refresh_attempt_at"] = observed
                        instruments[symbol] = previous
                    else:
                        instruments[symbol] = {"status": "failed", "error": error}
                elif not fetched:
                    if not path_for(root, symbol).exists():
                        previous = dict(instruments.get(symbol, {}))
                        previous["status"] = "no_data"
                        instruments[symbol] = previous
                else:
                    target = path_for(root, symbol)
                    had_archive = target.exists() and not args.force
                    current = read_records(target, symbol) if had_archive else {}
                    current.update(fetched)
                    metadata = write_records(target, current)
                    if args.latest and not had_archive:
                        metadata["status"] = "partial"
                        metadata["backfill_required"] = True
                    instruments[symbol] = metadata
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                errors.append(f"{symbol}: {error}")
                target = path_for(root, symbol)
                if target.exists():
                    previous = dict(instruments.get(symbol, {}))
                    previous["last_refresh_error"] = error
                    previous["last_refresh_attempt_at"] = observed
                    instruments[symbol] = previous
                else:
                    instruments[symbol] = {"status": "failed", "error": error}
            if completed % 10 == 0 or completed == len(pool):
                write_manifest(root, instruments, start, end, mode)
                LOG.info("progress %s/%s; failed=%s elapsed=%.1fs", completed, len(pool), len(errors), time.monotonic()-started)
            if time.monotonic() - started > args.max_runtime_seconds:
                raise TimeoutError(f"runtime cap after {completed}/{len(pool)} indexes")
    write_manifest(root, instruments, start, end, mode)
    states = {}
    for value in instruments.values():
        states[value.get("status", "unknown")] = states.get(value.get("status", "unknown"), 0) + 1
    LOG.info("finished instruments=%s states=%s", len(instruments), states)
    if errors:
        LOG.error("first failures: %s", "; ".join(errors[:10]))
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--backfill", action="store_true")
    group.add_argument("--latest", action="store_true")
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--tdx-source", type=Path, default=DEFAULT_TDX_SOURCE)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--symbol", action="append", help="limit this run to an index-pool symbol such as 000001.SH; repeatable")
    parser.add_argument("--max-runtime-seconds", type=int, default=MAX_RUNTIME)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--log-file", type=Path)
    args = parser.parse_args()
    if args.max_runtime_seconds < 1 or args.max_runtime_seconds > MAX_RUNTIME:
        parser.error(f"--max-runtime-seconds must be 1..{MAX_RUNTIME}")
    handlers = [logging.StreamHandler(sys.stdout)]
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers, force=True)
    try:
        return run(args)
    except Exception:
        LOG.exception("index daily history import failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
