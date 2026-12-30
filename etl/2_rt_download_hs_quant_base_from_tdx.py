# Usage (PowerShell; use the easy_tdx Python environment, not Hermes Python 3.9):
# $py = 'D:/tool/easy_tdx/.venv/Scripts/python.exe'
# $etl = 'D:/tool/pycharm_workspace/Hermes/etl/2_rt_download_hs_quant_base_from_tdx.py'
# Daily run (recommended after 16:00 China time): & $py $etl --latest
# Historical backfill (repeat --date for multiple days):
#   & $py $etl --date 20260706 --date 20260707
# Isolated output for validation:
#   & $py $etl --date 20260707 --data-dir D:/tool/dataset/tdx_test
# Show options: & $py $etl --help
# Default output: D:/tool/dataset/quant_data, one stock per JSONL line.
# Minute volume is in 100-share lots and amount is in CNY 10,000, matching PIT.
# Selected dates use raw TDX bars multiplied by local adjustment factors.
# Every published security needs an exact target-date factor. On a proven first
# trading day, a dated snapshot may initialize a separate local anchor file.
# Each date file is replaced only after successful validation. Do not run
# concurrent jobs for the same date.
"""Download PIT-adjusted one-minute A-share data into Hermes JSONL files."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


DEFAULT_DATA_DIR = Path(r"D:\tool\dataset\quant_data")
DEFAULT_TDX_SRC = Path(r"D:\tool\easy_tdx\src")
DEFAULT_ADJ_FACTOR_DIR = Path(r"D:\BaiduNetdiskDownload\复权\历史全量复权因子")
DEFAULT_NEW_LISTING_FACTOR_DIR = DEFAULT_ADJ_FACTOR_DIR / "new_listing_anchors"
DEFAULT_ADJ_FACTOR_SNAPSHOT_ROOT = Path(r"D:\BaiduNetdiskDownload\复权\复权因子")
DEFAULT_TUSHARE_CONFIG = Path(r"D:\tool\pycharm_workspace\quant_etl\config\quant_etl.toml")
DEFAULT_CFQUANT_ROOT = Path(r"D:\tool\pycharm_workspace\cfquant")
DEFAULT_STOCK_INFO = Path(r"D:\tool\dataset\source_data\source_data\stock_base_info.json")
EASTMONEY_HISTORY_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
EASTMONEY_HISTORY_FIELDS = (
    "SECURITY_CODE,SECUCODE,SECURITY_NAME_ABBR,BOARD_NAME,ORIG_BOARD_CODE,"
    "TOTAL_MARKET_CAP,NOTLIMITED_MARKETCAP_A,PE_TTM,PB_MRQ,TRADE_DATE"
)
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
PLACEHOLDER_META = [-1, -1, "", "", -1, -1]
DATE_PATTERN = re.compile(r"^\d{8}$")
MINUTE_BARS_PER_DAY = 240
QUERY_WINDOW = 700
CHINA_TIME = timezone(timedelta(hours=8))


def _load_tdx(args: argparse.Namespace) -> tuple[Any, Any, Any, Any, Any]:
    if sys.version_info < (3, 10):
        raise RuntimeError("easy_tdx requires Python 3.10 or newer; use the easy_tdx Python environment")
    tdx_src = args.tdx_src.resolve()
    if not tdx_src.exists():
        raise FileNotFoundError(f"easy_tdx source directory does not exist: {tdx_src}")
    sys.path.insert(0, str(tdx_src))
    try:
        from easy_tdx import Adjust, Market
        from easy_tdx.mac.client import MacClient
        from easy_tdx.mac.enums import Category, Period
    except ImportError as exc:
        raise RuntimeError(f"cannot import easy_tdx from {tdx_src}: {exc}") from exc
    return Adjust, Market, MacClient, Category, Period


def _market(info: dict[str, Any], code: str, Market: Any) -> Any:
    suffix = str(info.get("code", "")).upper().split(".")[-1]
    if suffix == "SH" or code.startswith("6"):
        return Market.SH
    if suffix == "SZ" or code.startswith(("0", "3")):
        return Market.SZ
    if suffix == "BJ" or code.startswith(("4", "8", "92")):
        return Market.BJ
    raise ValueError(f"unsupported A-share market: {code} ({info.get('code', '')})")


def _optional_number(value: Any, divisor: float = 1.0) -> float:
    if value is None or value == "" or value == "-":
        return -1
    try:
        number = float(value) / divisor
    except (TypeError, ValueError):
        return -1
    if not math.isfinite(number):
        return -1
    return round(number, 2 if divisor != 1.0 else 4)


def _metadata_by_date(date_s: str) -> dict[str, dict[str, Any]]:
    """Return date-matched valuation and industry fields for the A-share roster."""
    date = datetime.strptime(date_s, "%Y%m%d").strftime("%Y-%m-%d")
    params = {
        "sortColumns": "SECURITY_CODE",
        "sortTypes": "1",
        "pageSize": "10000",
        "pageNumber": "1",
        "reportName": "RPT_VALUEANALYSIS_DET",
        "columns": EASTMONEY_HISTORY_FIELDS,
        "filter": f"(TRADE_DATE='{date}')",
    }
    headers = {"User-Agent": USER_AGENT, "Referer": "https://data.eastmoney.com/"}
    records: list[dict[str, Any]] = []
    pages = 1
    for page in range(1, 100):
        params["pageNumber"] = str(page)
        request = Request(f"{EASTMONEY_HISTORY_URL}?{urlencode(params)}", headers=headers)
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                with urlopen(request, timeout=20) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                result = payload.get("result")
                if not isinstance(result, dict):
                    raise ValueError(f"no historical metadata returned for {date}")
                if page == 1:
                    pages = int(result.get("pages") or 1)
                page_records = result.get("data") or []
                if not isinstance(page_records, list):
                    raise ValueError(f"invalid historical metadata rows for {date}")
                records.extend(page_records)
                last_error = None
                break
            except (URLError, TimeoutError, json.JSONDecodeError, ValueError, OSError) as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
        if last_error is not None:
            raise RuntimeError(f"metadata request failed for {date}: {last_error}")
        if page >= pages:
            break

    result_by_code: dict[str, dict[str, Any]] = {}
    for row in records:
        code = str(row.get("SECURITY_CODE") or "")
        if not re.fullmatch(r"\d{6}", code) or str(row.get("TRADE_DATE") or "")[:10] != date:
            continue
        board_code = str(row.get("ORIG_BOARD_CODE") or "").strip()
        if board_code.isdigit() and int(board_code) > 0:
            industry_id = f"BK{int(board_code):04d}"
        elif board_code.upper().startswith("BK"):
            industry_id = board_code.upper()
        else:
            industry_id = "N/A"
        industry = row.get("BOARD_NAME")
        result_by_code[code] = {
            "i": [
                _optional_number(row.get("TOTAL_MARKET_CAP"), 100_000_000),
                _optional_number(row.get("NOTLIMITED_MARKETCAP_A"), 100_000_000),
                industry.strip() if isinstance(industry, str) else "",
                industry_id,
                _optional_number(row.get("PE_TTM")),
                _optional_number(row.get("PB_MRQ")),
            ],
            "name": str(row.get("SECURITY_NAME_ABBR") or ""),
            "code": str(row.get("SECUCODE") or code),
        }
    if not result_by_code:
        raise RuntimeError(f"no date-matched A-share metadata returned for {date}")
    return result_by_code


def _completed_date_cutoff() -> str:
    now = datetime.now(CHINA_TIME)
    cutoff_date = now.date() if now.hour >= 16 else now.date() - timedelta(days=1)
    return cutoff_date.strftime("%Y%m%d")


def _calendar(client: Any, Market: Any, Period: Any, historical: bool) -> list[str]:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            daily = client.get_stock_kline(
                Market.SH, "000001", Period.DAILY, count=10000 if historical else 20
            )
            if daily is not None and not daily.empty:
                return sorted({dt.strftime("%Y%m%d") for dt in daily["datetime"]})
            last_error = RuntimeError("TDX returned an empty daily index response")
        except Exception as exc:  # noqa: BLE001 - retry transient TDX read failures
            last_error = exc
        if attempt < 2:
            time.sleep(2)
    raise RuntimeError(
        f"TDX returned no daily index history after 3 attempts: {last_error}"
    ) from last_error


def _stock_quotes(client: Any, Category: Any, Market: Any) -> dict[str, dict[str, Any]]:
    """Get current A-share listings to include securities absent from valuation rows."""
    suffix_by_market = {int(Market.SH): "SH", int(Market.SZ): "SZ", int(Market.BJ): "BJ"}
    quotes = client.get_stock_quotes_list(Category.A, count=10000)
    result: dict[str, dict[str, Any]] = {}
    if quotes is None or quotes.empty:
        raise RuntimeError("TDX returned an empty current A-share roster")
    for row in quotes.itertuples(index=False):
        code = str(row.code)
        suffix = suffix_by_market.get(int(row.market))
        if re.fullmatch(r"\d{6}", code) and suffix:
            result[code] = {
                "i": PLACEHOLDER_META.copy(),
                "name": str(row.name or ""),
                "code": f"{code}.{suffix}",
            }
    return result


def _has_daily_activity(daily: Any, target: str) -> bool:
    if daily is None or daily.empty:
        return False
    return any(
        row.datetime.strftime("%Y%m%d") == target
        and (_finite(getattr(row, "vol", 0)) > 0
             or _finite(getattr(row, "amount", 0)) > 0)
        for row in daily.itertuples(index=False)
    )


def _first_active_date(daily: Any) -> str | None:
    """Return the first dated TDX daily bar with trading activity."""
    if daily is None or daily.empty:
        return None
    dates = {
        row.datetime.strftime("%Y%m%d")
        for row in daily.itertuples(index=False)
        if _finite(getattr(row, "vol", 0)) > 0
        or _finite(getattr(row, "amount", 0)) > 0
    }
    return min(dates) if dates else None


def _bootstrap_factor_file(path: Path, security_code: str, target: str, factor: float) -> None:
    """Atomically persist a first-trading-day factor for a newly listed security."""
    if path.exists():
        return
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError(f"invalid bootstrap factor for {security_code}: {factor!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(["code", "date", "adj_factor"])
            writer.writerow([security_code, target, str(factor)])
        os.replace(temp, path)
    except Exception:
        temp.unlink(missing_ok=True)
        raise


def _resolve_missing_factor(
    security_code: str,
    target: str,
    factor_path: Path,
    target_factor: float | None,
    daily: Any,
) -> str:
    """Classify a missing factor without guessing an existing price history."""
    target_active = _has_daily_activity(daily, target)
    if target_factor is None or factor_path.is_file():
        return "active_gap" if target_active else "inactive_gap"
    first_active_date = _first_active_date(daily)
    if target_active and first_active_date == target:
        _bootstrap_factor_file(factor_path, security_code, target, target_factor)
        return "bootstrapped"
    return "active_gap" if target_active else "inactive_gap"


def _exclude_missing_factor_codes(
    roster: dict[str, dict[str, Any]],
    daily_activity: dict[str, bool],
) -> tuple[list[str], list[str]]:
    with_activity: list[str] = []
    without_activity: list[str] = []
    for code, has_activity in daily_activity.items():
        roster.pop(code, None)
        (with_activity if has_activity else without_activity).append(code)
    return sorted(with_activity), sorted(without_activity)


def _load_existing(path: Path) -> dict[str, dict[str, Any]]:
    existing: dict[str, dict[str, Any]] = {}
    if not path.exists() or path.stat().st_size == 0:
        return existing
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict) or len(row) != 1:
                raise ValueError(f"expected one stock object per line at {path}:{line_number}")
            code, value = next(iter(row.items()))
            if code in existing:
                raise ValueError(f"duplicate stock {code} in {path}; refusing an ambiguous update")
            if not isinstance(value, dict) or not isinstance(value.get("d"), list):
                raise ValueError(f"invalid stock record for {code} at {path}:{line_number}")
            existing[code] = value
    return existing


def _load_sector_lists(path: Path) -> tuple[dict[str, list[str]], str]:
    if not path.is_file():
        raise FileNotFoundError(f"local sector snapshot does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"invalid local sector snapshot: {path}")
    result: dict[str, list[str]] = {}
    for code, info in payload.items():
        if not isinstance(info, dict):
            continue
        values = info.get("xt_bk")
        if isinstance(values, list):
            result[str(code).upper()] = [value.strip() for value in values if isinstance(value, str) and value.strip()]
    as_of_date = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y%m%d")
    return result, as_of_date


def _finite(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _factor_snapshot_path(snapshot_root: Path, target: str) -> Path:
    date = datetime.strptime(target, "%Y%m%d")
    day = date.strftime("%Y-%m-%d")
    month = date.strftime("%Y-%m")
    return snapshot_root / date.strftime("%Y") / month / day / f"{day}.csv"


def _confirm_tushare_notice(endpoint: str, token: str) -> bool:
    """Acknowledge one required proxy notice, with no credential in logs."""
    parts = urlsplit(endpoint)
    if parts.scheme not in {"http", "https"} or parts.netloc.lower() != "tl.kaixin8.top":
        return False
    base = "https://tl.kaixin8.top"
    headers = {"Accept": "application/json"}
    try:
        request = Request(f"{base}/account/notice/status", headers=headers)
        request.add_unredirected_header("X-API-Key", token)
        with urlopen(request, timeout=15) as response:
            status = json.loads(response.read(64 * 1024).decode("utf-8"))
        if not status.get("required") or not status.get("challenge") or not status.get("version"):
            return False
        body = json.dumps(
            {
                "challenge": status["challenge"],
                "version": status["version"],
                "acknowledged": True,
            }
        ).encode("utf-8")
        request = Request(
            f"{base}/account/notice/confirm",
            data=body,
            headers={**headers, "Content-Type": "application/json"},
        )
        request.add_unredirected_header("X-API-Key", token)
        with urlopen(request, timeout=15) as response:
            confirmed = json.loads(response.read(64 * 1024).decode("utf-8"))
        return bool(confirmed.get("valid_until"))
    except (URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
        return False


def _factor_on_date(path: Path, security_code: str, target: str) -> float | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"code", "date", "adj_factor"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"invalid historical factor schema: {path}")
        for row in reader:
            row_code = str(row.get("code") or "").upper()
            row_date = str(row.get("date") or "")
            if row_code != security_code or not DATE_PATTERN.fullmatch(row_date):
                raise ValueError(f"invalid historical factor row: {path}")
            if row_date > target:
                break
            if row_date == target:
                try:
                    factor = float(row.get("adj_factor", ""))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"invalid factor on {target}: {path}") from exc
                if not math.isfinite(factor) or factor <= 0:
                    raise ValueError(f"invalid factor on {target}: {path}")
                return factor
    return None


def _last_factor_on_or_before(path: Path, security_code: str, target: str) -> tuple[str, float] | None:
    if not path.is_file():
        return None
    latest: tuple[str, float] | None = None
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"code", "date", "adj_factor"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"invalid historical factor schema: {path}")
        for row in reader:
            row_code = str(row.get("code") or "").upper()
            row_date = str(row.get("date") or "")
            if row_code != security_code or not DATE_PATTERN.fullmatch(row_date):
                raise ValueError(f"invalid historical factor row: {path}")
            if row_date > target:
                break
            try:
                factor = float(row.get("adj_factor", ""))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid factor on {row_date}: {path}") from exc
            if not math.isfinite(factor) or factor <= 0:
                raise ValueError(f"invalid factor on {row_date}: {path}")
            latest = (row_date, factor)
    return latest


def _write_factor_snapshot(path: Path, factors: dict[str, float], target: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(["code", "date", "adj_factor"])
            for code in sorted(factors):
                writer.writerow([code, target, format(factors[code], ".10g")])
        os.replace(temp, path)
    except Exception:
        temp.unlink(missing_ok=True)
        raise


def _load_qmt_factor_snapshot(
    target: str,
    roster: dict[str, dict[str, Any]],
    factor_dir: Path,
    new_listing_factor_dir: Path,
    snapshot_path: Path,
    cfquant_root: Path,
) -> dict[str, float]:
    """Rebuild relative factors from QMT dividend events and a local anchor."""
    if not cfquant_root.is_dir():
        raise FileNotFoundError(f"cfquant root does not exist: {cfquant_root}")
    sys.path.insert(0, str(cfquant_root))
    from cfquant import xtdata
    from cfquant.client import close_client

    xtdata.configure(transport="center", host="127.0.0.1", port=2049, token="cfquant", timeout=20)
    factors: dict[str, float] = {}
    try:
        items = sorted(roster.items())
        for index, (stock, info) in enumerate(items, 1):
            security_code = str(info.get("code") or "").upper()
            path = _factor_file_path(security_code, factor_dir, new_listing_factor_dir)
            anchor = _last_factor_on_or_before(path, security_code, target)
            if anchor is None:
                continue
            anchor_date, anchor_factor = anchor
            events = xtdata.get_divid_factors(security_code)
            cumulative_anchor = 1.0
            cumulative_target = 1.0
            invalid_event: str | None = None
            if events is not None and not events.empty:
                for event_date, row in events.iterrows():
                    event_date = str(event_date)
                    try:
                        dr = float(row["dr"])
                    except (TypeError, ValueError):
                        invalid_event = event_date
                        break
                    if not math.isfinite(dr) or dr <= 0:
                        invalid_event = event_date
                        break
                    if event_date <= anchor_date:
                        cumulative_anchor *= dr
                    if event_date <= target:
                        cumulative_target *= dr
            if invalid_event is not None:
                print(
                    f"{target}: skipped {security_code} in QMT factor fallback; "
                    f"invalid dr on {invalid_event}",
                    flush=True,
                )
                continue
            if cumulative_anchor <= 0:
                raise ValueError(f"invalid QMT cumulative dr for {security_code}")
            factors[security_code] = anchor_factor * cumulative_target / cumulative_anchor
            if index % 250 == 0 or index == len(items):
                print(f"{target}: QMT factor fallback {index}/{len(items)}", flush=True)
    finally:
        close_client()
    if not factors:
        raise RuntimeError(f"QMT returned no factors with local anchors for {target}")
    _write_factor_snapshot(snapshot_path, factors, target)
    print(f"{target}: wrote QMT-derived adjustment snapshot for {len(factors)} securities", flush=True)
    return factors


def _factor_file_path(security_code: str, factor_dir: Path, new_listing_factor_dir: Path) -> Path:
    """Prefer the full archive, then use the supplemental new-listing anchor."""
    archived = factor_dir / f"{security_code}.csv"
    if archived.is_file():
        return archived
    return new_listing_factor_dir / f"{security_code}.csv"


def _load_factor_snapshot(target: str, snapshot_root: Path, config_path: Path) -> dict[str, float]:
    """Load the dated local snapshot, fetching and persisting it if absent."""
    path = _factor_snapshot_path(snapshot_root, target)
    if not path.exists():
        if not config_path.is_file():
            raise FileNotFoundError(f"Tushare configuration does not exist: {config_path}")
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        credentials = config.get("credentials", {})
        settings = config.get("tasks", {}).get("minute_history", {}).get("features", {})
        token = credentials.get("tushare_token")
        endpoint = credentials.get("tushare_url")
        if not token or not endpoint:
            raise RuntimeError("Tushare credentials are missing from the local configuration")

        attempts = min(3, max(1, int(settings.get("max_attempts", 3))))
        timeout = min(30, max(1, int(settings.get("timeout_seconds", 30))))
        max_bytes = min(128 * 1024 * 1024, max(1024, int(settings.get("max_response_bytes", 64 * 1024 * 1024))))
        body = json.dumps(
            {
                "api_name": "adj_factor",
                "params": {"trade_date": target},
                "fields": "",
                "token": token,
            }
        ).encode("utf-8")

        def request_payload() -> dict[str, Any]:
            request = Request(
                endpoint,
                data=body,
                headers={"Content-Type": "application/json", "Accept-Encoding": "gzip"},
            )
            with urlopen(request, timeout=timeout) as response:
                raw = response.read(max_bytes + 1)
                if len(raw) > max_bytes:
                    raise ValueError("Tushare adj_factor response exceeded configured size limit")
                if response.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8"), parse_float=Decimal)

        payload: dict[str, Any] | None = None
        last_error = ""
        for attempt in range(attempts):
            if attempt:
                time.sleep(min(1 + attempt, 5))
            try:
                payload = request_payload()
                break
            except (URLError, TimeoutError, json.JSONDecodeError, OSError, ValueError) as exc:
                last_error = type(exc).__name__ + ": " + str(exc)
        if payload is None:
            raise RuntimeError(f"Tushare adj_factor request failed for {target}: {last_error}")
        try:
            response_code = int(payload.get("code"))
        except (TypeError, ValueError):
            response_code = -1
        notice_required = "[notice_confirmation_required]" in str(payload.get("msg") or "")
        if response_code == 409 and notice_required and _confirm_tushare_notice(endpoint, token):
            try:
                payload = request_payload()
                response_code = int(payload.get("code"))
            except (OSError, TypeError, ValueError) as exc:
                raise RuntimeError("Tushare adj_factor request failed after notice confirmation") from exc
            notice_required = "[notice_confirmation_required]" in str(payload.get("msg") or "")
        if response_code != 0:
            detail = (
                "Tushare proxy requires account notice confirmation"
                if notice_required
                else "Tushare returned a non-success response"
            )
            raise RuntimeError(f"{detail} (error code {response_code})")
        data = payload.get("data")
        required_fields = {"ts_code", "trade_date", "adj_factor"}
        if not isinstance(data, dict) or not required_fields.issubset(data.get("fields", [])):
            raise ValueError("Tushare adj_factor response is missing required fields")
        indexes = {name: data["fields"].index(name) for name in required_fields}
        factors: dict[str, Decimal] = {}
        for row in data.get("items") or []:
            code = row[indexes["ts_code"]]
            factor_date = row[indexes["trade_date"]]
            try:
                factor = Decimal(str(row[indexes["adj_factor"]]))
            except (InvalidOperation, TypeError, ValueError) as exc:
                raise ValueError(f"invalid Tushare adjustment factor for {code}") from exc
            if (
                not isinstance(code, str)
                or not re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", code)
                or factor_date != target
                or not factor.is_finite()
                or factor <= 0
                or code in factors
            ):
                raise ValueError("Tushare adj_factor response contains an invalid or duplicate row")
            factors[code] = factor
        if not factors:
            raise RuntimeError(f"Tushare adj_factor returned no rows for {target}")

        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
        temp = Path(temp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output, lineterminator="\n")
                writer.writerow(["code", "date", "adj_factor"])
                for code in sorted(factors):
                    writer.writerow([code, target, str(factors[code])])
            os.replace(temp, path)
        except Exception:
            temp.unlink(missing_ok=True)
            raise

    with path.open("rb") as source:
        header = source.readline()
    try:
        header.decode("utf-8-sig")
        encoding = "utf-8-sig"
    except UnicodeDecodeError:
        encoding = "gbk"

    result: dict[str, float] = {}
    with path.open("r", encoding=encoding, newline="") as source:
        reader = csv.DictReader(source)
        if not {"code", "date", "adj_factor"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"invalid adjustment snapshot schema: {path}")
        for row in reader:
            code = str(row.get("code") or "").upper()
            factor_date = str(row.get("date") or "")
            try:
                factor = float(row.get("adj_factor", ""))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid factor in {path}: {code}") from exc
            if (
                not re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", code)
                or factor_date != target
                or not math.isfinite(factor)
                or factor <= 0
                or code in result
            ):
                raise ValueError(f"invalid or duplicate adjustment factor in {path}: {code}")
            result[code] = factor
    if not result:
        raise ValueError(f"empty adjustment factor snapshot: {path}")
    return result


def _adjustment_factors(
    target: str,
    roster: dict[str, dict[str, Any]],
    factor_dir: Path,
    snapshot: dict[str, float],
    new_listing_factor_dir: Path,
) -> dict[str, tuple[float, float, float, str]]:
    """Apply the PIT weight: the dated factor divided by the first factor."""
    factors: dict[str, tuple[float, float, float, str]] = {}
    errors: list[str] = []
    for stock, info in roster.items():
        security_code = str(info.get("code") or "").upper()
        if not re.fullmatch(r"\d{6}\.(SH|SZ|BJ)", security_code):
            errors.append(f"{stock}: invalid exchange-qualified security code {security_code!r}")
            continue
        path = _factor_file_path(security_code, factor_dir, new_listing_factor_dir)
        if not path.is_file():
            errors.append(f"{stock}: missing {path.name}")
            continue
        anchor_date = ""
        anchor_factor = 0.0
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as source:
                reader = csv.DictReader(source)
                if not {"code", "date", "adj_factor"}.issubset(reader.fieldnames or ()):
                    raise ValueError("expected code,date,adj_factor columns")
                row = next(reader, None)
                if row is None:
                    raise ValueError("empty historical factor file")
                if str(row.get("code") or "").upper() != security_code:
                    raise ValueError("historical factor file code mismatch")
                anchor_date = str(row.get("date") or "")
                if not DATE_PATTERN.fullmatch(anchor_date) or anchor_date > target:
                    raise ValueError(f"invalid historical anchor date {anchor_date!r}")
                anchor_factor = float(row["adj_factor"])
                if not math.isfinite(anchor_factor) or anchor_factor <= 0:
                    raise ValueError(f"invalid historical anchor factor {anchor_factor!r}")
        except (OSError, UnicodeError, csv.Error, TypeError, ValueError) as exc:
            errors.append(f"{stock}: {type(exc).__name__}: {exc}")
            continue
        target_factor = snapshot.get(security_code)
        if target_factor is None:
            target_factor = _factor_on_date(path, security_code, target)
        if target_factor is None:
            errors.append(f"{stock}: no exact factor in dated snapshot or history for {target}")
            continue
        weight = target_factor / anchor_factor
        factors[stock] = (target_factor, anchor_factor, weight, anchor_date)
    if errors:
        preview = "; ".join(errors[:8])
        raise RuntimeError(
            f"adjustment factors are incomplete for {len(errors)}/{len(roster)} stocks; "
            f"no output will be published. {preview}"
        )
    return factors


def _records_for_date(df: Any, target: str, price_weight: float) -> list[list[Any]]:
    if df is None or df.empty:
        return []
    rows: list[list[Any]] = []
    previous_close: float | None = None
    for row in df.itertuples(index=False):
        dt = row.datetime
        if dt.strftime("%Y%m%d") != target:
            continue
        open_, high, low, close, volume_shares, amount = map(
            float, (row.open, row.high, row.low, row.close, row.vol, row.amount)
        )
        open_ *= price_weight
        high *= price_weight
        low *= price_weight
        close *= price_weight
        if (
            not all(map(math.isfinite, (open_, high, low, close, volume_shares, amount)))
            or not (0 < low <= min(open_, close) <= max(open_, close) <= high)
            or min(volume_shares, amount) < 0
            or (volume_shares > 0 and amount == 0)
        ):
            raise ValueError(f"invalid OHLC, volume or amount at {dt}")
        float_shares_10k = _finite(getattr(row, "float_shares", 0.0))
        base = open_ if previous_close is None else previous_close
        change = close - base if base else 0.0
        change_pct = change / base * 100 if base else 0.0
        previous_close = close
        turnover_pct = (
            volume_shares / (float_shares_10k * 10000) * 100 if float_shares_10k > 0 else 0.0
        )
        rows.append(
            [
                dt.strftime("%Y%m%d%H%M00"),
                round(open_, 4),
                round(close, 4),
                round(high, 4),
                round(low, 4),
                round(volume_shares / 100),
                round(amount / 10000, 4),
                round(high - low, 4),
                round(change_pct, 4),
                round(change, 4),
                round(turnover_pct, 4),
            ]
        )
    minutes = [row[0][8:12] for row in rows]
    valid_session = all("0930" <= minute <= "1501" for minute in minutes)
    lunch_gaps = [
        (left, right)
        for left, right in zip(minutes, minutes[1:])
        if int(right[:2]) * 60 + int(right[2:]) - int(left[:2]) * 60 - int(left[2:]) > 30
    ]
    # TDX endpoints differ by one minute around the lunch break; validate the
    # session shape without requiring a single endpoint-label convention.
    if rows and (
        len(rows) != MINUTE_BARS_PER_DAY
        or minutes != sorted(set(minutes))
        or not valid_session
        or len(lunch_gaps) != 1
    ):
        raise ValueError(f"invalid trading session on {target}: {len(minutes)} bars")
    return rows


def _distance(dates: list[str], left: str, right: str) -> int:
    """Trading-session distance from left to right (positive if right is later)."""
    positions = {date: index for index, date in enumerate(dates)}
    if left in positions and right in positions:
        return positions[right] - positions[left]
    left_dt = datetime.strptime(left, "%Y%m%d")
    right_dt = datetime.strptime(right, "%Y%m%d")
    return max(1, abs((right_dt - left_dt).days) // 2) * (1 if right_dt > left_dt else -1)


def _fetch_target_day(
    client: Any,
    market: Any,
    code: str,
    target: str,
    expected_offset: int,
    calendar: list[str],
    Period: Any,
    Adjust: Any,
) -> Any:
    """Locate one date using TDX's newest-relative minute-bar offset."""
    start = max(0, expected_offset - QUERY_WINDOW // 2)
    upper_bound = expected_offset + QUERY_WINDOW
    for _ in range(10):
        frame = client.get_stock_kline(
            market,
            code,
            Period.MIN_1,
            start=start,
            count=QUERY_WINDOW,
            adjust=Adjust.NONE,
            bar_time="end",
        )
        if frame is None or frame.empty:
            if start == 0:
                return frame
            raise RuntimeError(f"TDX returned no minute bars around {target} for {code}")
        returned_dates = sorted({dt.strftime("%Y%m%d") for dt in frame["datetime"]})
        if target in returned_dates:
            target_rows = frame[frame["datetime"].map(lambda dt: dt.strftime("%Y%m%d") == target)]
            if len(target_rows) >= MINUTE_BARS_PER_DAY:
                return frame
            if not target_rows.empty:
                minutes = [dt.strftime("%H%M") for dt in target_rows["datetime"]]
                if minutes[-1] < "1501" and start > 0:
                    start = max(0, start - max(1, QUERY_WINDOW // 8))
                    continue
                if minutes[0] > "0930" and start < upper_bound:
                    start = min(upper_bound, start + max(1, QUERY_WINDOW // 8))
                    continue
            return frame
        oldest, newest = returned_dates[0], returned_dates[-1]
        if oldest <= target <= newest:
            # The security had no bars on this trading day (for example, it was suspended).
            return frame.iloc[0:0]
        if start == 0 and newest < target:
            # No newer bar exists for this security (suspension/delisting after its last bar).
            return frame.iloc[0:0]
        if newest < target:
            gap = max(1, _distance(calendar, newest, target))
            start = max(0, start - gap * MINUTE_BARS_PER_DAY)
        else:
            gap = max(1, _distance(calendar, target, oldest))
            start = min(upper_bound, start + gap * MINUTE_BARS_PER_DAY)
        if start >= upper_bound and target not in returned_dates:
            break
    raise RuntimeError(f"could not locate {target} in TDX minute history for {code}")


def _connect_clients(args: argparse.Namespace, MacClient: Any) -> tuple[str, int]:
    if args.host:
        probe = MacClient(host=args.host, port=args.port, timeout=20, heartbeat_interval=0)
        probe.connect()
    else:
        probe = MacClient.from_best_host(timeout=20, heartbeat_interval=0)
    try:
        return probe._host, probe._port
    finally:
        probe.close()


def _run_date(
    date: str,
    args: argparse.Namespace,
    metadata: dict[str, dict[str, Any]],
    adjustment_factors: dict[str, tuple[float, float, float, str]],
    calendar: list[str],
    expected_offset: int,
    host: str,
    port: int,
    Market: Any,
    MacClient: Any,
    Period: Any,
    Adjust: Any,
    clients: list[Any],
    clients_lock: threading.Lock,
    sector_lists: dict[str, list[str]],
    sector_snapshot_date: str,
    excluded_codes: set[str],
    skip_minute_codes: set[str],
) -> tuple[Path, int, int]:
    from easy_tdx.offline.quant_metadata import daily_turnover_pct, quant_metadata

    target = args.data_dir / f"hs_quant_base_{date}.json"
    old = _load_existing(target)
    roster = dict(metadata)
    for code, value in old.items():
        if code in excluded_codes:
            continue
        roster.setdefault(code, {
            "i": value.get("i", PLACEHOLDER_META.copy()),
            "name": value.get("name", ""),
            "code": value.get("code", code),
        })
    if not roster:
        raise RuntimeError(f"empty A-share roster for {date}")

    local = threading.local()

    def get_client() -> Any:
        client = getattr(local, "client", None)
        if client is None:
            client = MacClient(
                host=host,
                port=port,
                timeout=20,
                auto_reconnect=True,
                heartbeat_interval=0,
            )
            client.connect()
            local.client = client
            with clients_lock:
                clients.append(client)
        return client

    def fetch(item: tuple[str, dict[str, Any]]) -> tuple[str, list[list[Any]], str | None]:
        code, info = item
        if code in skip_minute_codes:
            return code, [], None
        try:
            frame = _fetch_target_day(
                get_client(),
                _market(info, code, Market),
                code,
                date,
                expected_offset,
                calendar,
                Period,
                Adjust,
            )
            return code, _records_for_date(frame, date, adjustment_factors[code][2]), None
        except Exception as exc:  # noqa: BLE001 - report all failed securities before writing
            return code, [], f"{type(exc).__name__}: {exc}"

    fetched: dict[str, list[list[Any]]] = {}
    errors: list[tuple[str, str]] = []
    items = sorted(roster.items())
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, (code, rows, error) in enumerate(executor.map(fetch, items), 1):
            fetched[code] = rows
            if error:
                errors.append((code, error))
            if index % 250 == 0 or index == len(items):
                print(f"{date}: downloaded {index}/{len(items)} stocks", flush=True)
    if errors:
        preview = "; ".join(f"{code}: {error}" for code, error in errors[:8])
        raise RuntimeError(f"{date}: TDX failed for {len(errors)} stocks; target file unchanged. {preview}")
    with_data = sum(bool(rows) for rows in fetched.values())
    if not with_data:
        raise RuntimeError(
            f"{date}: TDX returned no stock minute bars; target file unchanged"
        )
    short_days = [(code, len(rows)) for code, rows in fetched.items() if rows and len(rows) != MINUTE_BARS_PER_DAY]
    if short_days:
        preview = ", ".join(f"{code}={count}" for code, count in short_days[:8])
        raise RuntimeError(
            f"{date}: {len(short_days)} securities have incomplete minute sessions; "
            f"target file unchanged. {preview}"
        )

    result: dict[str, dict[str, Any]] = {}
    for code, info in roster.items():
        prior = old.get(code, {})
        bars = fetched[code]
        if not bars and prior.get("d"):
            prior_bars = prior["d"]
            zero_activity_placeholder = bool(prior_bars) and all(
                len(row) >= 7 and row[5] == 0 and row[6] == 0 for row in prior_bars
            )
            if not zero_activity_placeholder:
                raise RuntimeError(f"{date}: no replacement bars for {code}; target file unchanged")
        info_values = info.get("i", PLACEHOLDER_META)
        if info_values == PLACEHOLDER_META and prior.get("i"):
            info_values = prior["i"]
        daily_meta = quant_metadata(info_values, info.get("name") or prior.get("name", ""))
        total_mv = daily_meta.get("total_mv")
        circ_mv = daily_meta.get("circ_mv")
        if isinstance(total_mv, (float, int)) and total_mv >= 0:
            daily_meta["total_mv"] = round(total_mv / 100_000_000, 4)
        if isinstance(circ_mv, (float, int)) and circ_mv >= 0:
            daily_meta["circ_mv"] = round(circ_mv / 100_000_000, 4)
        industry_name = daily_meta.get("industry_name")
        code_with_market = str(info.get("code") or prior.get("code") or code).upper()
        sector_list = sector_lists.get(code_with_market, [])
        daily_meta.pop("xt_bk", None)
        daily_meta["sector_list"] = sector_list or ([industry_name] if industry_name else [])
        daily_meta["sector_list_source"] = (
            "local_stock_base_info_snapshot" if sector_list else "eastmoney_industry_fallback"
        )
        daily_meta["sector_list_as_of_date"] = sector_snapshot_date if sector_list else date
        daily_turnover = daily_turnover_pct(bars)
        if daily_turnover is None and len(bars) == MINUTE_BARS_PER_DAY:
            total_turnover = sum(row[10] for row in bars)
            has_volume = any(row[5] > 0 for row in bars)
            if total_turnover > 0 or not has_volume:
                daily_turnover = round(total_turnover, 4)
        daily_meta["turnover_pct"] = daily_turnover
        adj_factor, anchor_factor, adjustment_weight, anchor_date = adjustment_factors[code]
        daily_meta.update(
            {
                "adj_factor": adj_factor,
                "adjustment_anchor_factor": anchor_factor,
                "adjustment_anchor_date": anchor_date,
                "adjustment_basis": "daily_adj_divided_by_first_adj",
                "adjustment_weight": round(adjustment_weight, 12),
                "adjustment_offset": 0,
                "adjustment_basis_uses_future_actions": False,
                "front_adjusted": False,
            }
        )
        result[code] = {
            "i": daily_meta,
            "d": bars,
            "code": info.get("code", prior.get("code", code)),
            "name": info.get("name", prior.get("name", "")),
        }

    fd, temp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tdx.tmp", dir=args.data_dir)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", buffering=1024 * 1024) as output:
            for code in sorted(result):
                output.write(
                    json.dumps(
                        {code: result[code]}, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                    ) + "\n"
                )
        return temp, len(result), with_data
    except Exception:
        temp.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download PIT-adjusted one-minute A-share files from TDX."
    )
    parser.add_argument("--latest", action="store_true", help="refresh the latest completed trading day (default)")
    parser.add_argument("--date", action="append", help="historical date YYYYMMDD; repeat to select multiple days")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--adj-factor-dir", type=Path, default=DEFAULT_ADJ_FACTOR_DIR)
    parser.add_argument(
        "--new-listing-factor-dir", type=Path, default=DEFAULT_NEW_LISTING_FACTOR_DIR
    )
    parser.add_argument("--adj-factor-snapshot-root", type=Path, default=DEFAULT_ADJ_FACTOR_SNAPSHOT_ROOT)
    parser.add_argument("--tushare-config", type=Path, default=DEFAULT_TUSHARE_CONFIG)
    parser.add_argument("--cfquant-root", type=Path, default=DEFAULT_CFQUANT_ROOT)
    parser.add_argument("--stock-info", type=Path, default=DEFAULT_STOCK_INFO)
    parser.add_argument("--tdx-src", type=Path, default=DEFAULT_TDX_SRC)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--host", help="optional TDX MAC host; default selects the best host")
    parser.add_argument("--port", type=int, help="optional TDX MAC port")
    args = parser.parse_args()
    sector_lists, sector_snapshot_date = _load_sector_lists(args.stock_info)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.port is not None and not args.host:
        parser.error("--port requires --host")
    if args.date and args.latest:
        parser.error("use either --latest or --date, not both")
    dates = sorted(set(args.date or []))
    for date in dates:
        if not DATE_PATTERN.fullmatch(date):
            parser.error(f"invalid --date value: {date}; expected YYYYMMDD")
        try:
            datetime.strptime(date, "%Y%m%d")
        except ValueError:
            parser.error(f"invalid calendar date: {date}")

    Adjust, Market, MacClient, Category, Period = _load_tdx(args)
    host, port = _connect_clients(args, MacClient)
    cutoff = _completed_date_cutoff()
    metadata_by_date: dict[str, dict[str, dict[str, Any]]] = {}
    with MacClient(host=host, port=port, timeout=20, heartbeat_interval=0) as probe:
        calendar = _calendar(probe, Market, Period, bool(dates))
        eligible = [date for date in calendar if date <= cutoff]
        if not eligible:
            raise RuntimeError("TDX returned no completed trading date")
        if not dates:
            dates = [eligible[-1]]
        for date in dates:
            if date not in eligible:
                raise ValueError(f"{date} is not a completed trading date in the TDX calendar")
        quotes = _stock_quotes(probe, Category, Market) if dates == [eligible[-1]] and calendar[-1] == dates[0] else {}
    for date in dates:
        metadata_by_date[date] = _metadata_by_date(date)
    factor_snapshots_by_date: dict[str, dict[str, float]] = {}
    for date in dates:
        snapshot_path = _factor_snapshot_path(args.adj_factor_snapshot_root, date)
        try:
            factor_snapshots_by_date[date] = _load_factor_snapshot(
                date, args.adj_factor_snapshot_root, args.tushare_config
            )
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"{date}: Tushare factor snapshot unavailable, trying MiniQMT: {exc}", flush=True)
            factor_snapshots_by_date[date] = _load_qmt_factor_snapshot(
                date,
                metadata_by_date[date],
                args.adj_factor_dir,
                args.new_listing_factor_dir,
                snapshot_path,
                args.cfquant_root,
            )
    quote_only_without_factor: list[str] = []
    ignored_quote_only_without_factor: list[tuple[str, bool]] = []
    for code, info in quotes.items():
        target = dates[0]
        if code in metadata_by_date[target]:
            continue
        if code in factor_snapshots_by_date[target]:
            metadata_by_date[target][code] = info
        else:
            quote_only_without_factor.append(code)
    if quote_only_without_factor:
        with MacClient(host=host, port=port, timeout=20, heartbeat_interval=0) as probe:
            for code in quote_only_without_factor:
                info = quotes[code]
                daily = probe.get_stock_kline(
                    _market(info, code, Market), code, Period.DAILY, count=10, adjust=Adjust.NONE
                )
                ignored_quote_only_without_factor.append(
                    (code, _has_daily_activity(daily, dates[0]))
                )
        if ignored_quote_only_without_factor:
            details = [
                "{}({})".format(
                    code,
                    "TDX daily activity present" if has_activity else "no TDX daily activity",
                )
                for code, has_activity in sorted(ignored_quote_only_without_factor)
            ]
            print(
                f"{dates[0]}: ignored {len(ignored_quote_only_without_factor)} quote-only "
                "symbols without a dated adjustment factor: " + ", ".join(details),
                flush=True,
            )
    factor_rosters_by_date: dict[str, dict[str, dict[str, Any]]] = {}
    missing_factor_with_activity: dict[str, list[str]] = {}
    missing_factor_without_activity: dict[str, list[str]] = {}
    skipped_factor_codes: dict[str, set[str]] = {}
    no_trade_minute_codes: dict[str, set[str]] = {}
    bootstrapped_factor_codes: dict[str, list[str]] = {}
    for date in dates:
        factor_roster = dict(metadata_by_date[date])
        existing = _load_existing(args.data_dir / f"hs_quant_base_{date}.json")
        for code, value in existing.items():
            factor_roster.setdefault(
                code,
                {
                    "i": value.get("i", PLACEHOLDER_META.copy()),
                    "name": value.get("name", ""),
                    "code": value.get("code", code),
                },
            )
        missing_factor_candidates: list[tuple[str, dict[str, Any]]] = []
        inactive_prior_codes: set[str] = set()
        for code, info in factor_roster.items():
            prior_bars = existing.get(code, {}).get("d", [])
            has_prior_activity = any(
                len(row) >= 7 and (row[5] > 0 or row[6] > 0) for row in prior_bars
            )
            if code in existing and not has_prior_activity:
                inactive_prior_codes.add(code)
            security_code = str(info.get("code") or "").upper()
            factor_path = _factor_file_path(
                security_code, args.adj_factor_dir, args.new_listing_factor_dir
            )
            if security_code in factor_snapshots_by_date[date] and factor_path.is_file():
                continue
            if (security_code not in factor_snapshots_by_date[date]
                    and factor_path.is_file()
                    and _factor_on_date(factor_path, security_code, date) is not None):
                continue
            missing_factor_candidates.append((code, info))
        missing_factor_codes = {code for code, _ in missing_factor_candidates}
        skip_minute: set[str] = set()
        missing_factor_activity_by_code: dict[str, bool] = {}
        bootstrap_codes: set[str] = set()
        daily_checks = dict(missing_factor_candidates)
        daily_checks.update(
            (code, factor_roster[code])
            for code in inactive_prior_codes
            if code not in daily_checks and code in factor_roster
        )
        if daily_checks:
            with MacClient(host=host, port=port, timeout=20, heartbeat_interval=0) as probe:
                for code, info in daily_checks.items():
                    daily = probe.get_stock_kline(
                        _market(info, code, Market),
                        code,
                        Period.DAILY,
                        count=10000,
                        adjust=Adjust.NONE,
                    )
                    has_daily_activity = _has_daily_activity(daily, date)
                    if code in missing_factor_codes:
                        security_code = str(info.get("code") or "").upper()
                        target_factor = factor_snapshots_by_date[date].get(security_code)
                        resolution = _resolve_missing_factor(
                            security_code,
                            date,
                            _factor_file_path(
                                security_code, args.adj_factor_dir, args.new_listing_factor_dir
                            ),
                            target_factor,
                            daily,
                        )
                        if resolution == "bootstrapped":
                            bootstrap_codes.add(code)
                        else:
                            missing_factor_activity_by_code[code] = has_daily_activity
                    elif code in inactive_prior_codes and not has_daily_activity:
                        skip_minute.add(code)
        if bootstrap_codes:
            bootstrapped_factor_codes[date] = sorted(bootstrap_codes)
        active_gaps, inactive_gaps = _exclude_missing_factor_codes(
            factor_roster, missing_factor_activity_by_code)
        if active_gaps:
            missing_factor_with_activity[date] = active_gaps
        if inactive_gaps:
            missing_factor_without_activity[date] = inactive_gaps
        if missing_factor_activity_by_code:
            skipped_factor_codes[date] = set(missing_factor_activity_by_code)
        if not factor_roster:
            raise RuntimeError(f"no securities with exact adjustment factors for {date}")
        if skip_minute:
            no_trade_minute_codes[date] = skip_minute
        factor_rosters_by_date[date] = factor_roster
    adjustment_factors_by_date = {}
    for date in dates:
        adjustment_factors_by_date[date] = _adjustment_factors(
            date,
            factor_rosters_by_date[date],
            args.adj_factor_dir,
            factor_snapshots_by_date[date],
            args.new_listing_factor_dir,
        )
    args.data_dir.mkdir(parents=True, exist_ok=True)
    print(f"TDX MAC {host}:{port}; raw bars + first-factor PIT adjustment; {len(dates)} trading day(s)", flush=True)
    for date, codes in missing_factor_with_activity.items():
        print(
            f"{date}: skipped {len(codes)} securities with TDX daily activity but no exact "
            f"adjustment factor: {', '.join(sorted(codes))}",
            flush=True,
        )
    for date, codes in missing_factor_without_activity.items():
        print(
            f"{date}: skipped {len(codes)} securities without TDX daily activity or an exact "
            f"adjustment factor: {', '.join(sorted(codes))}",
            flush=True,
        )
    for date, codes in no_trade_minute_codes.items():
        print(f"{date}: {len(codes)} prior zero-activity placeholders have no TDX daily bar", flush=True)
    for date, codes in bootstrapped_factor_codes.items():
        print(
            f"{date}: bootstrapped first-trading-day adjustment factors for newly listed securities: "
            + ", ".join(codes),
            flush=True,
        )
    staged: list[tuple[str, Path, int, int]] = []
    clients: list[Any] = []
    clients_lock = threading.Lock()
    try:
        for date in dates:
            offset = (len(calendar) - calendar.index(date) - 1) * MINUTE_BARS_PER_DAY
            # Check minute-history availability before requesting the entire universe.
            with MacClient(host=host, port=port, timeout=20, heartbeat_interval=0) as probe:
                index_bars = _fetch_target_day(
                    probe,
                    Market.SH,
                    "000001",
                    date,
                    offset,
                    calendar,
                    Period,
                    Adjust,
                )
            if index_bars is None or index_bars.empty or not any(
                dt.strftime("%Y%m%d") == date for dt in index_bars["datetime"]
            ):
                raise RuntimeError(f"TDX minute history does not contain the Shanghai Composite for {date}")
            temp, stock_count, with_data = _run_date(
                date,
                args,
                factor_rosters_by_date[date],
                adjustment_factors_by_date[date],
                calendar,
                offset,
                host,
                port,
                Market,
                MacClient,
                Period,
                Adjust,
                clients,
                clients_lock,
                sector_lists,
                sector_snapshot_date,
                skipped_factor_codes.get(date, set()),
                no_trade_minute_codes.get(date, set()),
            )
            staged.append((date, temp, stock_count, with_data))
        for date, temp, stock_count, with_data in staged:
            os.replace(temp, args.data_dir / f"hs_quant_base_{date}.json")
            print(f"{date}: wrote {stock_count} stocks; {with_data} with minute bars", flush=True)
    finally:
        for client in clients:
            try:
                client.close()
            except Exception:  # noqa: BLE001 - cleanup must continue
                pass
        for _, temp, _, _ in staged:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
