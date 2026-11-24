"""Backfill date-matched A-share universe, industry, share-count and valuation snapshots.

Usage (PowerShell):
  $py = 'D:/tool/easy_tdx/.venv/Scripts/python.exe'
  $etl = 'D:/tool/pycharm_workspace/Hermes/etl/eastmoney_historical_reference_backfill.py'
  # Backfill a bounded historical range; rerun the same command to resume.
  & $py $etl --from-date 20180102 --to-date 20261120 --root D:/tool/dataset --max-dates 2500
  # Daily update after the stock-minute task has published today's completed date.
  & $py $etl --latest --force --root D:/tool/dataset
  # Inspect options.
  & $py $etl --help

The historical endpoint has verified data from 2018-01-02. Each trading date is
published atomically as gzip JSONL. Existing valid partitions are retained;
failed dates stop the run and can be retried safely. Network access is limited
to one date at a time, with bounded request retries and an overall run limit.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import math
import msvcrt
import os
import re
import sys
import time
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


LOG = logging.getLogger("eastmoney_historical_reference")
API_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
DATASET_NAME = "historical_reference"
SUPPORTED_FROM = "20180102"
DEFAULT_ROOT = Path(r"D:\tool\dataset")
DEFAULT_MAX_DATES = 250
MAX_PAGES = 10
PAGE_SIZE = 10_000
REQUEST_TIMEOUT_SECONDS = 8
REQUEST_ATTEMPTS = 3
MAX_RUN_SECONDS = 8 * 60 * 60
CHINA = timezone(timedelta(hours=8))
DATE_RE = re.compile(r"^\d{8}$")
FIELD_NAMES = (
    "SECURITY_CODE,SECUCODE,SECURITY_NAME_ABBR,ORG_CODE,TRADE_MARKET,BOARD_CODE,"
    "BOARD_NAME,ORIG_BOARD_CODE,TOTAL_MARKET_CAP,NOTLIMITED_MARKETCAP_A,CLOSE_PRICE,"
    "TOTAL_SHARES,FREE_SHARES_A,PE_TTM,PE_LAR,PB_MRQ,PS_TTM,PCF_OCF_LAR,"
    "PCF_OCF_TTM,PEG_CAR,TRADE_DATE"
)
FIELD_CONTRACT = {
    "code": "A-share six-digit security code as returned by Eastmoney.",
    "secu_code": "Provider security code including exchange suffix.",
    "name": "Security name on the requested trade date; ST flags are inferred from this name.",
    "trade_market": "Eastmoney provider market identifier; raw provider code.",
    "industry_code": "ORIG_BOARD_CODE, primary industry/board code supplied for that date.",
    "industry_name": "BOARD_NAME, primary industry/board name supplied for that date.",
    "total_market_cap_cny": "TOTAL_MARKET_CAP, CNY.",
    "non_limited_a_market_cap_cny": "NOTLIMITED_MARKETCAP_A, CNY; provider's non-limited A-share capitalization field.",
    "close_price_cny": "CLOSE_PRICE, CNY per share; source-date unadjusted close.",
    "total_shares": "TOTAL_SHARES, shares.",
    "free_shares_a": "FREE_SHARES_A, shares.",
    "pe_ttm": "PE_TTM, provider's trailing-twelve-month P/E.",
    "pe_last_annual": "PE_LAR, provider's last-annual-report P/E.",
    "pb_mrq": "PB_MRQ, provider's most-recent-quarter P/B.",
    "ps_ttm": "PS_TTM, provider's trailing-twelve-month P/S.",
    "pcf_ocf_last_annual": "PCF_OCF_LAR, provider's operating-cash-flow price multiple, last annual report.",
    "pcf_ocf_ttm": "PCF_OCF_TTM, provider's operating-cash-flow price multiple, TTM.",
    "peg_car": "PEG_CAR, provider field; preserve provider value and interpretation.",
    "observed_universe_member": "True means the security appeared in the date-filtered provider result; it is not an exchange suspension flag.",
    "is_st_or_risk_warning_name": "Inferred from a historical name prefix (*ST, ST, S*ST, SST, or PT); not an official status field.",
}


def _parse_date(value: str, label: str) -> date:
    if not DATE_RE.fullmatch(value):
        raise ValueError(f"{label} must be YYYYMMDD: {value}")
    try:
        return datetime.strptime(value, "%Y%m%d").date()
    except ValueError as exc:
        raise ValueError(f"invalid {label}: {value}") from exc


def _number(value: Any) -> float | None:
    if value is None or value == "" or value == "-":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _historical_calendar(root: Path) -> list[str]:
    """Use existing market-data dates; avoid fabricating weekdays as trading days."""
    dates: set[str] = set()
    cache_path = root / "daily_price_cache" / "dates.json"
    if cache_path.is_file():
        payload = json.loads(cache_path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, list):
            raise ValueError(f"invalid trading calendar file: {cache_path}")
        dates.update(str(item) for item in payload if DATE_RE.fullmatch(str(item)))

    quant_dir = root / "quant_data"
    if quant_dir.is_dir():
        for path in quant_dir.glob("hs_quant_base_*.json"):
            candidate = path.stem.rsplit("_", 1)[-1]
            if DATE_RE.fullmatch(candidate) and path.stat().st_size > 0:
                dates.add(candidate)

    if not dates:
        raise FileNotFoundError(
            f"no local trading calendar found under {root}; expected daily_price_cache/dates.json "
            "or non-empty quant_data/hs_quant_base_YYYYMMDD.json files"
        )
    return sorted(dates)


def _latest_completed_quant_date(root: Path) -> str:
    quant_dir = root / "quant_data"
    now = datetime.now(CHINA)
    cutoff = now.date() if now.hour >= 16 else now.date() - timedelta(days=1)
    candidates: list[str] = []
    if quant_dir.is_dir():
        for path in quant_dir.glob("hs_quant_base_*.json"):
            candidate = path.stem.rsplit("_", 1)[-1]
            if DATE_RE.fullmatch(candidate) and path.stat().st_size > 0:
                if _parse_date(candidate, "quant data date") <= cutoff:
                    candidates.append(candidate)
    if not candidates:
        raise RuntimeError(f"no completed quant-data date is available in {quant_dir}")
    return max(candidates)


def _fetch_page(trade_date: str, page: int) -> tuple[list[dict[str, Any]], int, int]:
    date_text = _parse_date(trade_date, "trade date").strftime("%Y-%m-%d")
    params = {
        "sortColumns": "SECURITY_CODE",
        "sortTypes": "1",
        "pageSize": str(PAGE_SIZE),
        "pageNumber": str(page),
        "reportName": "RPT_VALUEANALYSIS_DET",
        "columns": FIELD_NAMES,
        "filter": f"(TRADE_DATE='{date_text}')",
    }
    request = Request(
        f"{API_URL}?{urlencode(params)}",
        headers={"User-Agent": "Mozilla/5.0", "Referer": "https://data.eastmoney.com/"},
    )
    last_error: Exception | None = None
    for attempt in range(REQUEST_ATTEMPTS):
        try:
            with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if payload.get("success") is not True:
                raise RuntimeError(
                    f"provider rejected {date_text}: code={payload.get('code')} message={payload.get('message')}"
                )
            result = payload.get("result")
            if not isinstance(result, dict):
                raise ValueError(f"provider returned no result object for {date_text}")
            rows = result.get("data")
            if not isinstance(rows, list):
                raise ValueError(f"provider returned invalid rows for {date_text}")
            return rows, int(result.get("count") or 0), int(result.get("pages") or 1)
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError, RuntimeError, ValueError) as exc:
            last_error = exc
            if attempt + 1 < REQUEST_ATTEMPTS:
                delay = 1.0 * (2**attempt)
                LOG.warning(
                    "%s page %s request %s/%s failed (%s); retrying in %.0fs",
                    trade_date,
                    page,
                    attempt + 1,
                    REQUEST_ATTEMPTS,
                    type(exc).__name__,
                    delay,
                )
                time.sleep(delay)
    raise RuntimeError(
        f"historical reference request failed for {trade_date} page {page}: "
        f"{type(last_error).__name__}: {last_error}"
    )


def _fetch_date(trade_date: str) -> tuple[list[dict[str, Any]], int]:
    first_rows, expected_count, pages = _fetch_page(trade_date, 1)
    if pages < 1 or pages > MAX_PAGES:
        raise RuntimeError(f"unexpected page count for {trade_date}: {pages}; limit={MAX_PAGES}")
    rows = list(first_rows)
    if expected_count <= 0 or not rows:
        raise RuntimeError(f"provider returned no historical security rows for {trade_date}")
    for page in range(2, pages + 1):
        page_rows, page_count, page_total = _fetch_page(trade_date, page)
        if page_count != expected_count or page_total != pages:
            raise RuntimeError(f"provider page count changed during {trade_date} retrieval")
        rows.extend(page_rows)
    if len(rows) != expected_count:
        raise RuntimeError(
            f"provider row count mismatch for {trade_date}: got {len(rows)}, expected {expected_count}"
        )

    normalized_date = _parse_date(trade_date, "trade date").strftime("%Y-%m-%d")
    codes: set[str] = set()
    for row in rows:
        code = str(row.get("SECURITY_CODE") or "")
        if not re.fullmatch(r"\d{6}", code):
            raise ValueError(f"invalid security code in {trade_date} response: {code!r}")
        if code in codes:
            raise ValueError(f"duplicate security code in {trade_date} response: {code}")
        codes.add(code)
        if str(row.get("TRADE_DATE") or "")[:10] != normalized_date:
            raise ValueError(f"provider returned a row from another date for {trade_date}: {row.get('TRADE_DATE')}")
    return rows, expected_count


def _status_flag(name: str) -> bool:
    normalized = re.sub(r"\s+", "", name).upper()
    return normalized.startswith(("*ST", "ST", "S*ST", "SST", "PT"))


def _record(trade_date: str, observed_at: str, row: dict[str, Any]) -> dict[str, Any]:
    name = str(row.get("SECURITY_NAME_ABBR") or "")
    industry_code = str(row.get("ORIG_BOARD_CODE") or "")
    return {
        "schema_version": 1,
        "source": "eastmoney",
        "dataset": DATASET_NAME,
        "partition": trade_date,
        "observed_at": observed_at,
        "data": {
            "trade_date": trade_date,
            "code": str(row["SECURITY_CODE"]),
            "secu_code": str(row.get("SECUCODE") or ""),
            "name": name,
            "is_st_or_risk_warning_name": _status_flag(name),
            "observed_universe_member": True,
            "trade_market": str(row.get("TRADE_MARKET") or ""),
            "industry_code": industry_code,
            "industry_name": str(row.get("BOARD_NAME") or ""),
            "board_code": str(row.get("BOARD_CODE") or ""),
            "organization_code": str(row.get("ORG_CODE") or ""),
            "total_market_cap_cny": _number(row.get("TOTAL_MARKET_CAP")),
            "non_limited_a_market_cap_cny": _number(row.get("NOTLIMITED_MARKETCAP_A")),
            "close_price_cny": _number(row.get("CLOSE_PRICE")),
            "total_shares": _number(row.get("TOTAL_SHARES")),
            "free_shares_a": _number(row.get("FREE_SHARES_A")),
            "pe_ttm": _number(row.get("PE_TTM")),
            "pe_last_annual": _number(row.get("PE_LAR")),
            "pb_mrq": _number(row.get("PB_MRQ")),
            "ps_ttm": _number(row.get("PS_TTM")),
            "pcf_ocf_last_annual": _number(row.get("PCF_OCF_LAR")),
            "pcf_ocf_ttm": _number(row.get("PCF_OCF_TTM")),
            "peg_car": _number(row.get("PEG_CAR")),
        },
    }


def _partition_path(root: Path, trade_date: str) -> Path:
    return root / "source_data" / "eastmoney" / DATASET_NAME / f"{trade_date}.jsonl.gz"


def _validate_partition(path: Path, trade_date: str) -> tuple[int, str]:
    count = 0
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        for line in source:
            item = json.loads(line)
            if item.get("dataset") != DATASET_NAME or item.get("partition") != trade_date:
                raise ValueError(f"invalid dataset or partition in {path}")
            data = item.get("data")
            if not isinstance(data, dict) or data.get("trade_date") != trade_date:
                raise ValueError(f"invalid row date in {path}")
            count += 1
    if count == 0:
        raise ValueError(f"empty historical reference partition: {path}")
    return count, hashlib.sha256(path.read_bytes()).hexdigest()


def _write_partition(root: Path, trade_date: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path = _partition_path(root, trade_date)
    path.parent.mkdir(parents=True, exist_ok=True)
    observed_at = datetime.now(CHINA).isoformat()
    temp = path.with_name(f".{trade_date}.{os.getpid()}.tmp")
    try:
        with temp.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as compressed:
                for row in rows:
                    encoded = json.dumps(
                        _record(trade_date, observed_at, row),
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    ).encode("utf-8")
                    compressed.write(encoded + b"\n")
            raw.flush()
            os.fsync(raw.fileno())
        _validate_partition(temp, trade_date)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    count, sha256 = _validate_partition(path, trade_date)
    return {
        "file": path.name,
        "records": count,
        "bytes": path.stat().st_size,
        "sha256": sha256,
        "observed_at": observed_at,
    }


def _manifest_path(root: Path) -> Path:
    return root / "source_data" / "eastmoney" / DATASET_NAME / "manifest.json"


def _update_manifest(root: Path, updates: dict[str, dict[str, Any]]) -> None:
    path = _manifest_path(root)
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "schema_version": 1,
            "dataset": DATASET_NAME,
            "source": "Eastmoney data center RPT_VALUEANALYSIS_DET",
            "provider_history_verified_from": SUPPORTED_FROM,
            "field_contract": FIELD_CONTRACT,
            "partitions": {},
        }
    manifest["generated_at"] = datetime.now(CHINA).isoformat()
    manifest.setdefault("partitions", {}).update(updates)
    manifest["partition_count"] = len(manifest["partitions"])
    if manifest["partitions"]:
        manifest["first_partition"] = min(manifest["partitions"])
        manifest["last_partition"] = max(manifest["partitions"])
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with temp.open("rb+") as source:
            os.fsync(source.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def _run_lock(root: Path) -> Iterator[None]:
    lock_path = root / "logs" / "historical_reference" / "backfill.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        if lock.seek(0, os.SEEK_END) == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("another historical reference import is already running") from exc
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _setup_logging(log_file: Path | None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers,
        force=True,
    )


def run(args: argparse.Namespace) -> int:
    root = args.root.resolve()
    if args.latest:
        dates = [_latest_completed_quant_date(root)]
    else:
        start = _parse_date(args.from_date, "from-date")
        end = _parse_date(args.to_date, "to-date")
        if start > end:
            raise ValueError("from-date must be earlier than or equal to to-date")
        if start.strftime("%Y%m%d") < SUPPORTED_FROM:
            raise ValueError(
                f"this provider has verified daily valuation coverage only from {SUPPORTED_FROM}; "
                "earlier dates require a different source"
            )
        calendar = _historical_calendar(root)
        dates = [item for item in calendar if args.from_date <= item <= args.to_date]
        if not dates:
            raise ValueError(f"no local trading dates in requested range {args.from_date}..{args.to_date}")
        if len(dates) > args.max_dates:
            LOG.warning("requested %s dates; this run is capped at %s dates", len(dates), args.max_dates)
            dates = dates[: args.max_dates]

    started = time.monotonic()
    succeeded = skipped = 0
    manifest_updates: dict[str, dict[str, Any]] = {}
    with _run_lock(root):
        for index, trade_date in enumerate(dates, 1):
            if time.monotonic() - started >= args.max_run_seconds:
                raise TimeoutError(f"run time limit reached after {index - 1} of {len(dates)} dates")
            path = _partition_path(root, trade_date)
            if path.exists() and not args.force:
                count, digest = _validate_partition(path, trade_date)
                manifest_updates[trade_date] = {
                    "file": path.name,
                    "records": count,
                    "bytes": path.stat().st_size,
                    "sha256": digest,
                }
                skipped += 1
                LOG.info("%s already complete (%s securities)", trade_date, count)
                continue

            rows, expected_count = _fetch_date(trade_date)
            meta = _write_partition(root, trade_date, rows)
            manifest_updates[trade_date] = meta
            succeeded += 1
            elapsed = time.monotonic() - started
            LOG.info(
                "%s published %s/%s securities (%s bytes); progress %s/%s; elapsed %.1fs",
                trade_date,
                meta["records"],
                expected_count,
                meta["bytes"],
                index,
                len(dates),
                elapsed,
            )
            time.sleep(args.delay_seconds)
        _update_manifest(root, manifest_updates)

    LOG.info(
        "completed range %s..%s: fetched=%s skipped=%s partitions=%s",
        dates[0],
        dates[-1],
        succeeded,
        skipped,
        len(dates),
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--latest", action="store_true", help="update latest completed date found in quant_data")
    mode.add_argument("--from-date", help="historical range start, YYYYMMDD; requires --to-date")
    parser.add_argument("--to-date", help="historical range end, YYYYMMDD")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--max-dates", type=int, default=DEFAULT_MAX_DATES)
    parser.add_argument("--max-run-seconds", type=int, default=MAX_RUN_SECONDS)
    parser.add_argument("--delay-seconds", type=float, default=0.2)
    parser.add_argument("--force", action="store_true", help="replace valid existing partitions in the selected range")
    parser.add_argument("--log-file", type=Path)
    args = parser.parse_args()
    if args.from_date and not args.to_date:
        parser.error("--from-date requires --to-date")
    if args.to_date and not args.from_date:
        parser.error("--to-date requires --from-date")
    if args.max_dates < 1 or args.max_dates > 2500:
        parser.error("--max-dates must be between 1 and 2500")
    if args.max_run_seconds < 1 or args.max_run_seconds > MAX_RUN_SECONDS:
        parser.error(f"--max-run-seconds must be between 1 and {MAX_RUN_SECONDS}")
    if args.delay_seconds < 0 or args.delay_seconds > 10:
        parser.error("--delay-seconds must be between 0 and 10")
    _setup_logging(args.log_file)
    try:
        return run(args)
    except Exception:
        LOG.exception("historical reference import failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
