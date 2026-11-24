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
# Selected dates are fetched again with QFQ bars; availability depends on TDX
# minute history and the date-specific valuation metadata provider.
# Each date file is replaced only after successful validation. Do not run
# concurrent jobs for the same date.
"""Download QFQ one-minute A-share data into Hermes JSONL files."""

from __future__ import annotations

import argparse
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
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


DEFAULT_DATA_DIR = Path(r"D:\tool\dataset\quant_data")
DEFAULT_TDX_SRC = Path(r"D:\tool\easy_tdx\src")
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
    daily = client.get_stock_kline(Market.SH, "000001", Period.DAILY, count=10000 if historical else 20)
    if daily is None or daily.empty:
        raise RuntimeError("TDX returned no daily index history")
    return sorted({dt.strftime("%Y%m%d") for dt in daily["datetime"]})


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


def _finite(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _records_for_date(df: Any, target: str) -> list[list[Any]]:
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
                round(amount),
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
            adjust=Adjust.QFQ,
            bar_time="end",
        )
        if frame is None or frame.empty:
            if start == 0:
                return frame
            raise RuntimeError(f"TDX returned no minute bars around {target} for {code}")
        returned_dates = sorted({dt.strftime("%Y%m%d") for dt in frame["datetime"]})
        if target in returned_dates:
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
) -> tuple[Path, int, int]:
    from easy_tdx.offline.quant_metadata import quant_metadata

    target = args.data_dir / f"hs_quant_base_{date}.json"
    old = _load_existing(target)
    roster = dict(metadata)
    for code, value in old.items():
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
            return code, _records_for_date(frame, date), None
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
            raise RuntimeError(f"{date}: no replacement bars for {code}; target file unchanged")
        info_values = info.get("i", PLACEHOLDER_META)
        if info_values == PLACEHOLDER_META and prior.get("i"):
            info_values = prior["i"]
        result[code] = {
            "i": quant_metadata(info_values),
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
        description="Download full-universe, QFQ one-minute A-share files from the TDX service."
    )
    parser.add_argument("--latest", action="store_true", help="refresh the latest completed trading day (default)")
    parser.add_argument("--date", action="append", help="historical date YYYYMMDD; repeat to select multiple days")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--tdx-src", type=Path, default=DEFAULT_TDX_SRC)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--host", help="optional TDX MAC host; default selects the best host")
    parser.add_argument("--port", type=int, help="optional TDX MAC port")
    args = parser.parse_args()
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
    for code, info in quotes.items():
        metadata_by_date[dates[0]].setdefault(code, info)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    print(f"TDX MAC {host}:{port}; QFQ; {len(dates)} trading day(s)", flush=True)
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
                metadata_by_date[date],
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
